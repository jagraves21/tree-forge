"""Tests for Negamax.

Negamax is a second formulation of Minimax, so most of its tests compare
the two: for a zero-sum evaluator they have to return the same move and
score, visit the same positions and leave the same entries in the table.
The remaining tests cover what is specific to Negamax: the evaluator is
asked about the player to move, and games in which a player moves twice
in a row.
"""

import inspect
from dataclasses import asdict
from math import inf
from threading import Event

import pytest

from tree_forge.algorithms import negamax as negamax_module
from tree_forge.algorithms._base import _TreeSearch
from tree_forge.algorithms.minimax import Minimax
from tree_forge.algorithms.negamax import Negamax
from tree_forge.caching import TranspositionTable
from tree_forge.core.models import (
	Outcome,
	SearchLimits,
	SearchTerminationReason,
)

from .conftest import (
	DEEP_SCORES,
	DEEP_TREE,
	SHALLOW_SCORES,
	SHALLOW_TREE,
	TRANSPOSITION_SCORES,
	TRANSPOSITION_TREE,
	InvalidMoveOrdering,
	ReversingMoveOrdering,
	TableEvaluator,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
	TreeState,
)
from .test_minimax_limits import TickingClock

THREE_TREE = {
	"root": ("x", "y", "z"),
	"x": ("x1",),
	"y": ("y1",),
	"z": ("z1",),
}

TREES = {
	"shallow": (SHALLOW_TREE, SHALLOW_SCORES),
	"deep": (DEEP_TREE, DEEP_SCORES),
	"transposition": (TRANSPOSITION_TREE, TRANSPOSITION_SCORES),
	"three": (THREE_TREE, {"x1": 1.5, "y1": 4.0, "z1": 2.0}),
	"tie": (THREE_TREE, {"x1": 2.0, "y1": 2.0, "z1": 2.0}),
}


class ZeroSumEvaluator(TableEvaluator):
	"""Table evaluator whose values for the two players are opposite.

	TableEvaluator values nonterminal positions from the perspective of
	whoever the search asks about, which suits Minimax, because it
	always asks about the root player. Negamax asks about the player to
	move, so the values have to be zero-sum, as Evaluator requires.
	"""

	def evaluate_non_terminal(self, state, player, ply, depth) -> float:
		value = super().evaluate_non_terminal(state, player, ply, depth)

		return value if player == 1 else -value


class ExtraTurnGame(TreeGame):
	"""Tree game in which some moves let the same player move again."""

	def __init__(self, tree, scores, extra_turn=()) -> None:
		super().__init__(tree, scores)

		self.extra_turn = set(extra_turn)

	def make_move(self, state, move):
		undo_data = super().make_move(state, move)

		if move.destination in self.extra_turn:
			state.current_player = 3 - state.current_player

		return undo_data


def names_of(tree) -> list[str]:
	return sorted(set(tree) | {child for c in tree.values() for child in c})


def values_for(tree) -> dict[str, float]:
	return {
		name: float((index * 3) % 7 - 3)
		for index, name in enumerate(names_of(tree))
	}


def make_game(name: str) -> TreeGame:
	tree, scores = TREES[name]

	return TreeGame(tree, scores)


def build(
	cls,
	game: TreeGame,
	depth: int | None = 2,
	values=None,
	**kwargs,
):
	limit_names = ("node_limit", "time_limit_seconds", "cancellation_event")
	limits = {name: kwargs.pop(name) for name in limit_names if name in kwargs}

	kwargs.setdefault(
		"evaluator",
		ZeroSumEvaluator(values=values, terminal_scores=game.scores),
	)

	return cls(
		game,
		limits=SearchLimits(max_depth=depth, **limits),
		**kwargs,
	)


def table_options(variant: str) -> dict:
	if variant == "none":
		return {}

	return {
		"canonicalizer": TreeCanonicalizer(),
		"transposition_table": TranspositionTable(
			dependency_tracking=variant == "tracking",
		),
	}


def comparable(result) -> dict:
	"""Everything a search reports, except how long it took."""
	statistics = asdict(result.statistics)
	statistics.pop("elapsed_time_seconds")

	return {
		"best_move": result.best_move,
		"score": result.score,
		"completed": result.completed,
		"reason": result.termination_reason,
		**statistics,
	}


def entries_of(search, tree) -> dict:
	table = search.transposition_table

	if table is None:
		return {}

	return {
		(name, player): table.get((name, player))
		for name in names_of(tree)
		for player in (1, 2)
	}


def run_both(tree_name: str, depth, **kwargs):
	"""Run Minimax and Negamax on separate copies of the same game."""
	tree, _ = TREES[tree_name]
	variant = kwargs.pop("variant", "none")
	results = []

	for cls in (Minimax, Negamax):
		game = make_game(tree_name)
		search = build(
			cls,
			game,
			depth,
			values=values_for(tree),
			**table_options(variant),
			**kwargs,
		)

		results.append((search.search(game.initial_state()), search, game))

	return results


class TestNegamaxStructure:
	def test_it_is_built_on_the_shared_base_class(self) -> None:
		assert issubclass(Negamax, _TreeSearch)

	def test_it_is_not_a_kind_of_minimax(self) -> None:
		assert not issubclass(Negamax, Minimax)
		assert not issubclass(Minimax, Negamax)

	def test_the_search_contains_no_outcome_scores_of_its_own(self) -> None:
		assert "terminal_score" not in inspect.getsource(negamax_module)


class TestNegamaxEqualsMinimax:
	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3, None])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("variant", ["none", "table", "tracking"])
	@pytest.mark.parametrize("ordering", [False, True])
	def test_the_searches_are_the_same(
		self,
		tree: str,
		depth,
		alpha_beta: bool,
		variant: str,
		ordering: bool,
	) -> None:
		kwargs = {"alpha_beta": alpha_beta, "variant": variant}

		if ordering:
			kwargs["move_ordering"] = ReversingMoveOrdering()

		(minimax, minimax_search, minimax_game), (
			negamax,
			negamax_search,
			negamax_game,
		) = run_both(tree, depth, **kwargs)

		assert comparable(negamax) == comparable(minimax)
		assert negamax_game.made == minimax_game.made
		assert negamax_game.unmade == minimax_game.unmade
		assert entries_of(negamax_search, TREES[tree][0]) == entries_of(
			minimax_search,
			TREES[tree][0],
		)

	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("variant", ["none", "table", "tracking"])
	def test_iterative_deepening_is_the_same(
		self,
		tree: str,
		depth: int,
		alpha_beta: bool,
		variant: str,
	) -> None:
		(minimax, minimax_search, minimax_game), (
			negamax,
			negamax_search,
			negamax_game,
		) = run_both(
			tree,
			depth,
			alpha_beta=alpha_beta,
			variant=variant,
			iterative_deepening=True,
		)

		assert comparable(negamax) == comparable(minimax)
		assert negamax_game.made == minimax_game.made
		assert entries_of(negamax_search, TREES[tree][0]) == entries_of(
			minimax_search,
			TREES[tree][0],
		)

	@pytest.mark.parametrize("tree", ["shallow", "deep", "three"])
	@pytest.mark.parametrize("node_limit", range(1, 14))
	@pytest.mark.parametrize("deepening", [False, True])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	def test_interrupted_searches_are_the_same(
		self,
		tree: str,
		node_limit: int,
		deepening: bool,
		alpha_beta: bool,
	) -> None:
		(minimax, _, _), (negamax, _, _) = run_both(
			tree,
			3,
			node_limit=node_limit,
			alpha_beta=alpha_beta,
			iterative_deepening=deepening,
		)

		assert comparable(negamax) == comparable(minimax)

	@pytest.mark.parametrize("time_limit", [2.0, 3.0, 4.0, 5.0, 6.0, 9.0])
	@pytest.mark.parametrize("deepening", [False, True])
	def test_time_limited_searches_are_the_same(
		self,
		time_limit: float,
		deepening: bool,
	) -> None:
		(minimax, _, _), (negamax, _, _) = run_both(
			"deep",
			3,
			time_limit_seconds=time_limit,
			clock=TickingClock(),
			iterative_deepening=deepening,
		)

		assert comparable(negamax) == comparable(minimax)

	def test_a_cancelled_search_is_the_same(self) -> None:
		event = Event()
		event.set()

		(minimax, _, _), (negamax, _, _) = run_both(
			"shallow",
			2,
			cancellation_event=event,
		)

		assert comparable(negamax) == comparable(minimax)
		assert negamax.termination_reason is SearchTerminationReason.CANCELLED

	@pytest.mark.parametrize("alpha_beta", [False, True])
	def test_equal_moves_are_decided_by_the_move_ordering(
		self,
		alpha_beta: bool,
	) -> None:
		(_, _, _), (negamax, _, _) = run_both("tie", 2, alpha_beta=alpha_beta)

		assert negamax.best_move == TreeMove("x")


class TestNegamaxResults:
	def test_the_best_move_and_score(self, game: TreeGame) -> None:
		result = build(Negamax, game).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score == 3.0
		assert result.completed is True

	def test_the_node_counts_are_the_same_as_for_minimax(
		self,
		game: TreeGame,
	) -> None:
		plain = build(Negamax, game).search(game.initial_state())
		pruned = build(Negamax, game, alpha_beta=True).search(
			game.initial_state()
		)

		assert plain.statistics.nodes_visited == 7
		assert pruned.statistics.nodes_visited == 6
		assert pruned.statistics.cutoffs == 1

	def test_the_game_is_left_as_it_was(self, game: TreeGame) -> None:
		state = game.initial_state()

		build(Negamax, game, alpha_beta=True).search(state)

		assert state == game.initial_state()
		assert sorted(game.made) == sorted(game.unmade)

	def test_the_score_is_from_the_root_players_perspective(self) -> None:
		# Player 2 is to move and wins at "w" (a loss for player 1).
		game = TreeGame({"root": ("w", "l")}, {"w": -4.0, "l": 4.0})
		state = TreeState("root", 2)

		result = build(Negamax, game, 1).search(state)

		assert result.best_move == TreeMove("w")
		assert result.score == 4.0


class TestNegamaxEvaluator:
	def test_the_evaluator_is_asked_about_the_player_to_move(
		self,
		game: TreeGame,
	) -> None:
		evaluator = ZeroSumEvaluator(terminal_scores=game.scores)

		build(Negamax, game, 1, evaluator=evaluator).search(
			game.initial_state()
		)

		# The positions after the first move have player 2 to move.
		assert [(node, player) for node, player, *_ in evaluator.evaluations] == [
			("a", 2),
			("b", 2),
		]

	def test_minimax_asks_about_the_root_player_instead(
		self,
		game: TreeGame,
	) -> None:
		evaluator = ZeroSumEvaluator(terminal_scores=game.scores)

		build(Minimax, game, 1, evaluator=evaluator).search(
			game.initial_state()
		)

		assert [player for _, player, *_ in evaluator.evaluations] == [1, 1]

	def test_a_value_for_the_player_to_move_is_negated_for_the_root(
		self,
	) -> None:
		game = TreeGame({"root": ("a",)}, {})
		evaluator = ZeroSumEvaluator(values={"a": 2.5})

		result = build(Negamax, game, 1, evaluator=evaluator).search(
			game.initial_state()
		)

		# The evaluator values "a" at -2.5 for player 2, who is to move.
		assert result.score == 2.5

	def test_the_outcome_is_relative_to_the_player_to_move(self) -> None:
		# Player 1 wins at "t", where player 2 is to move.
		game = TreeGame({"root": ("t",)}, {"t": 3.0})
		evaluator = ZeroSumEvaluator(terminal_scores=game.scores)

		result = build(Negamax, game, 1, evaluator=evaluator).search(
			game.initial_state()
		)

		assert evaluator.evaluations == [("t", 2, Outcome.LOSS, 1, 0)]
		assert result.score == 3.0

	def test_terminal_positions_are_asked_for_the_outcome_of_the_mover(
		self,
		game: TreeGame,
	) -> None:
		outcomes = []
		original = game.outcome

		def outcome(state, player):
			outcomes.append((state.node, player))

			return original(state, player)

		game.outcome = outcome

		build(Negamax, game, 2).search(game.initial_state())

		# a1, a2, b1 and b2 are terminal with player 1 to move.
		assert outcomes == [("a1", 1), ("a2", 1), ("b1", 1), ("b2", 1)]

	def test_the_default_evaluator_values_wins_and_losses_at_infinity(
		self,
	) -> None:
		game = TreeGame(
			{"root": ("w",), "x": ("l",)},
			{"w": 1.0, "l": -1.0},
		)

		assert Negamax(game).search(TreeState("root", 1)).score == inf
		assert Negamax(game).search(TreeState("x", 1)).score == -inf

	def test_the_default_evaluator_values_draws_at_zero(self) -> None:
		game = TreeGame({"root": ("d",)}, {"d": 0.0})

		result = Negamax(game).search(TreeState("root", 1))

		assert result.score == 0.0
		assert str(result.score) == "0.0"

	def test_an_invalid_move_ordering_is_rejected(self, game: TreeGame) -> None:
		search = build(
			Negamax,
			game,
			move_ordering=InvalidMoveOrdering("add"),
		)

		with pytest.raises(ValueError, match="MoveOrdering"):
			search.search(game.initial_state())


class TestNegamaxWithExtraTurns:
	"""A player who moves twice keeps the same perspective.

	From "a" player 1 moves again, so the score of "a" must not be
	negated on its way to the root.
	"""

	TREE = {
		"root": ("a", "b"),
		"a": ("a1", "a2"),
		"b": ("b1", "b2"),
	}
	SCORES = {"a1": 3.0, "a2": 5.0, "b1": 2.0, "b2": 7.0}

	def game(self) -> ExtraTurnGame:
		return ExtraTurnGame(self.TREE, self.SCORES, extra_turn={"a"})

	def test_the_best_move_and_score(self) -> None:
		game = self.game()

		result = build(Negamax, game).search(game.initial_state())

		# Player 1 takes "a" and then the better of 3 and 5.
		assert result.best_move == TreeMove("a")
		assert result.score == 5.0

	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("variant", ["none", "table", "tracking"])
	@pytest.mark.parametrize("depth", [1, 2, None])
	def test_it_agrees_with_minimax(
		self,
		alpha_beta: bool,
		variant: str,
		depth,
	) -> None:
		results = []

		for cls in (Minimax, Negamax):
			game = self.game()
			search = build(
				cls,
				game,
				depth,
				values={"a": 1.0, "b": -1.0},
				alpha_beta=alpha_beta,
				**table_options(variant),
			)

			results.append(comparable(search.search(game.initial_state())))

		assert results[1] == results[0]

	def test_the_other_side_of_the_extra_turn(self) -> None:
		# Player 2 is to move at "b" and picks the smaller score.
		game = ExtraTurnGame(self.TREE, self.SCORES, extra_turn={"b"})

		result = build(Negamax, game).search(game.initial_state())

		# Player 1 at "b" moves again and takes 7; at "a" player 2 takes 3.
		assert result.best_move == TreeMove("b")
		assert result.score == 7.0


class TestNegamaxLimits:
	@pytest.mark.parametrize("node_limit", [1, 2, 3, 4, 5, 6])
	def test_the_node_limit_is_exact(
		self,
		game: TreeGame,
		node_limit: int,
	) -> None:
		result = build(Negamax, game, node_limit=node_limit).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == node_limit
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	def test_the_best_completed_root_move_is_returned(
		self,
		game: TreeGame,
	) -> None:
		result = build(Negamax, game, node_limit=4).search(
			game.initial_state()
		)

		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_the_first_ranked_move_is_the_fallback(
		self,
		game: TreeGame,
	) -> None:
		result = build(
			Negamax,
			game,
			node_limit=2,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score is None

	@pytest.mark.parametrize("node_limit", range(1, 16))
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("tracking", [False, True])
	def test_a_table_filled_by_an_interrupted_search_stays_correct(
		self,
		node_limit: int,
		alpha_beta: bool,
		tracking: bool,
		deep_game: TreeGame,
	) -> None:
		def search(table, **limits):
			return build(
				Negamax,
				deep_game,
				3,
				alpha_beta=alpha_beta,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=table,
				**limits,
			)

		fresh = search(TranspositionTable(dependency_tracking=tracking)).search(
			deep_game.initial_state()
		)

		table = TranspositionTable(dependency_tracking=tracking)

		search(table, node_limit=node_limit).search(deep_game.initial_state())
		resumed = search(table).search(deep_game.initial_state())

		assert resumed.score == fresh.score
		assert resumed.best_move == fresh.best_move


class TestNegamaxConfiguration:
	def test_a_table_requires_a_canonicalizer(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="canonicalizer"):
			Negamax(game, transposition_table=TranspositionTable())

	def test_iterative_deepening_needs_a_limit(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="Iterative deepening"):
			Negamax(
				game,
				limits=SearchLimits(max_depth=None),
				iterative_deepening=True,
			)


class TestNegamaxWindowsWithExtraTurns:
	"""An extra turn below a narrowed window.

	Player 1 searches "d" first and is then sure of 4. At "c" player 2
	is to move, and "e" lets player 2 move again, so the window that
	"c" received has to be passed to "e" unchanged, as seen from the
	same player.
	"""

	TREE = {
		"root": ("d", "c"),
		"d": ("d1", "d2"),
		"c": ("e", "f"),
		"e": ("e1", "e2"),
	}
	SCORES = {"d1": 4.0, "d2": 6.0, "f": 9.0, "e1": 8.0, "e2": 3.0}

	def game(self) -> ExtraTurnGame:
		return ExtraTurnGame(self.TREE, self.SCORES, extra_turn={"e"})

	def test_the_best_move_and_score(self) -> None:
		game = self.game()

		result = build(Negamax, game, alpha_beta=True, depth=None).search(
			game.initial_state()
		)

		# "d" is worth 4 (player 2 takes the smaller of 4 and 6). At "c"
		# player 2 gets at most 3 from "e", so "c" is worse for player 1.
		assert result.best_move == TreeMove("d")
		assert result.score == 4.0

	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("variant", ["none", "table", "tracking"])
	@pytest.mark.parametrize("deepening", [False, True])
	def test_it_agrees_with_minimax_in_every_detail(
		self,
		alpha_beta: bool,
		variant: str,
		deepening: bool,
	) -> None:
		results = []
		searches = []

		for cls in (Minimax, Negamax):
			game = self.game()
			search = build(
				cls,
				game,
				4,
				values={name: 0.5 for name in names_of(self.TREE)},
				alpha_beta=alpha_beta,
				iterative_deepening=deepening,
				**table_options(variant),
			)

			results.append(comparable(search.search(game.initial_state())))
			searches.append((search, game))

		assert results[1] == results[0]
		assert searches[1][1].made == searches[0][1].made
		assert entries_of(searches[1][0], self.TREE) == entries_of(
			searches[0][0],
			self.TREE,
		)
