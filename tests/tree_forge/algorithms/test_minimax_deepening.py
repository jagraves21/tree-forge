"""Tests for iterative deepening in Minimax.

The shallow tree has two plies. Searching it to depth 1 visits three
nodes (the root and its two children, which are evaluated), searching it
to depth 2 visits seven.

The three-move tree has a root with the moves x, y and z, each followed
by one terminal position. Its depth 1 values are x=1, y=0 and z=0, so x
is the best move after the first iteration. Its depth 2 values are
x=1.5, y=4 and z=2. The first iteration visits four nodes (root, x, y,
z). The second visits root, x, x1, y, y1, z, z1, with x first because it
was the best move of the first iteration.
"""

from threading import Event

import pytest

from tree_forge.algorithms.minimax import Minimax
from tree_forge.caching import TranspositionTable
from tree_forge.core.models import (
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
	TableEvaluator,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
)
from .test_minimax_limits import TickingClock

THREE_TREE = {
	"root": ("x", "y", "z"),
	"x": ("x1",),
	"y": ("y1",),
	"z": ("z1",),
}
THREE_SCORES = {"x1": 1.5, "y1": 4.0, "z1": 2.0}
THREE_VALUES = {"x": 1.0, "y": 0.0, "z": 0.0}

# Every move is worth the same at depth 2, so the move ordering decides.
# At depth 1 "y" looks best, so it is searched first at depth 2.
TIE_SCORES = {"x1": 2.0, "y1": 2.0, "z1": 2.0}
TIE_VALUES = {"x": 0.0, "y": 1.0, "z": 0.0}

TREES = {
	"shallow": (SHALLOW_TREE, SHALLOW_SCORES),
	"deep": (DEEP_TREE, DEEP_SCORES),
	"transposition": (TRANSPOSITION_TREE, TRANSPOSITION_SCORES),
	"three": (THREE_TREE, THREE_SCORES),
	"tie": (THREE_TREE, TIE_SCORES),
}


def make_game(name: str) -> TreeGame:
	tree, scores = TREES[name]

	return TreeGame(tree, scores)


def make_search(
	game: TreeGame,
	depth: int | None = 2,
	deepening: bool = True,
	values=None,
	**kwargs,
) -> Minimax:
	limit_names = ("node_limit", "time_limit_seconds", "cancellation_event")
	limits = {name: kwargs.pop(name) for name in limit_names if name in kwargs}

	kwargs.setdefault(
		"evaluator",
		TableEvaluator(values=values, terminal_scores=game.scores),
	)

	return Minimax(
		game,
		limits=SearchLimits(max_depth=depth, **limits),
		iterative_deepening=deepening,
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


class TestDeepeningEqualsFixedDepth:
	"""The last iteration answers like a search straight to that depth."""

	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3, 4])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("variant", ["none", "table", "tracking"])
	def test_the_result_is_the_same(
		self,
		tree: str,
		depth: int,
		alpha_beta: bool,
		variant: str,
	) -> None:
		values = TIE_VALUES if tree == "tie" else THREE_VALUES

		direct_game = make_game(tree)
		direct = make_search(
			direct_game,
			depth,
			deepening=False,
			values=values,
			alpha_beta=alpha_beta,
			**table_options(variant),
		).search(direct_game.initial_state())

		deepened_game = make_game(tree)
		deepened = make_search(
			deepened_game,
			depth,
			values=values,
			alpha_beta=alpha_beta,
			**table_options(variant),
		).search(deepened_game.initial_state())

		assert deepened.best_move == direct.best_move
		assert deepened.score == direct.score
		assert deepened.completed is True


class TestDeepeningSearchOrder:
	def test_equal_moves_are_still_decided_by_the_move_ordering(self) -> None:
		game = make_game("tie")

		result = make_search(game, 2, values=TIE_VALUES).search(
			game.initial_state()
		)

		# "y" is searched first at depth 2, but "x" ranks higher.
		assert result.best_move == TreeMove("x")
		assert result.score == 2.0

	def test_the_previous_best_move_is_searched_first(self) -> None:
		game = make_game("tie")

		make_search(game, 2, values=TIE_VALUES).search(game.initial_state())

		# Depth 1 makes x, y and z. Depth 2 starts with y, the best of
		# depth 1, and then goes through the others in order.
		assert game.made == ["x", "y", "z", "y", "y1", "x", "x1", "z", "z1"]

	def test_without_deepening_the_order_is_the_normal_one(self) -> None:
		game = make_game("tie")

		make_search(game, 2, deepening=False, values=TIE_VALUES).search(
			game.initial_state()
		)

		assert game.made == ["x", "x1", "y", "y1", "z", "z1"]

	def test_the_first_iteration_has_no_preferred_move(
		self,
		game: TreeGame,
	) -> None:
		make_search(game, 1).search(game.initial_state())

		assert game.made == ["a", "b"]


class TestDeepeningResult:
	def test_the_iterations_are_counted(self, game: TreeGame) -> None:
		result = make_search(game, 2).search(game.initial_state())

		assert result.statistics.iterations_completed == 2
		assert result.statistics.completed_depth == 2
		assert result.completed is True

	def test_the_statistics_add_up_all_iterations(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 2).search(game.initial_state())

		assert result.statistics.nodes_visited == 3 + 7

	def test_a_search_without_deepening_does_not_count_iterations(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 2, deepening=False).search(
			game.initial_state()
		)

		assert result.statistics.iterations_completed is None

	def test_a_solved_root_ends_the_search_before_the_depth_limit(
		self,
		game: TreeGame,
	) -> None:
		# All leaves are terminal, so the second iteration proves the
		# result and deeper iterations would repeat it.
		result = make_search(game, 5).search(game.initial_state())

		assert result.statistics.iterations_completed == 2
		assert result.statistics.completed_depth == 2
		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_alpha_beta_searches_go_on_to_the_depth_limit(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 4, alpha_beta=True).search(
			game.initial_state()
		)

		assert result.statistics.iterations_completed == 4
		assert result.statistics.completed_depth == 4
		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_without_a_depth_limit_the_solved_root_ends_the_search(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, None, node_limit=10_000).search(
			game.initial_state()
		)

		assert result.completed is True
		assert result.statistics.completed_depth == 2
		assert result.score == 3.0

	def test_without_any_limit_it_is_refused(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="Iterative deepening"):
			make_search(game, None)


class TestDeepeningNodeLimit:
	def test_the_limit_applies_to_all_iterations_together(
		self,
		game: TreeGame,
	) -> None:
		# The first iteration takes three nodes, so the second one is
		# stopped after two more.
		result = make_search(game, 2, node_limit=5).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 5
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	def test_the_last_completed_iteration_is_returned(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 2, node_limit=5).search(
			game.initial_state()
		)

		# At depth 1 both moves are worth 0 and "a" ranks first.
		assert result.best_move == TreeMove("a")
		assert result.score == 0.0
		assert result.statistics.completed_depth == 1
		assert result.statistics.iterations_completed == 1

	def test_enough_nodes_complete_every_iteration(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 2, node_limit=10).search(
			game.initial_state()
		)

		assert result.completed is True
		assert result.score == 3.0

	def test_a_limit_inside_the_first_iteration_reports_its_progress(
		self,
		game: TreeGame,
	) -> None:
		# The root and "a" are visited; "a" is complete and worth 0.
		result = make_search(game, 2, node_limit=2).search(
			game.initial_state()
		)

		assert result.best_move == TreeMove("a")
		assert result.score == 0.0
		assert result.statistics.iterations_completed == 0
		assert result.statistics.completed_depth is None

	def test_a_limit_before_any_root_move_is_complete_falls_back(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, 2, node_limit=1).search(
			game.initial_state()
		)

		assert result.best_move == TreeMove("a")
		assert result.score is None


class TestDeepeningPartialIteration:
	def make(self, node_limit: int):
		game = TreeGame(THREE_TREE, THREE_SCORES)
		search = make_search(
			game,
			2,
			values=THREE_VALUES,
			node_limit=node_limit,
		)

		return search.search(game.initial_state())

	def test_the_first_iteration_makes_x_the_best_move(self) -> None:
		result = self.make(4)

		assert result.completed is False
		assert result.best_move == TreeMove("x")
		assert result.score == 1.0

	def test_before_the_previous_best_is_complete_nothing_changes(
		self,
	) -> None:
		# Six nodes: the first iteration, then the root and x. x is not done.
		result = self.make(6)

		assert result.best_move == TreeMove("x")
		assert result.score == 1.0

	def test_the_previous_best_alone_gives_the_old_score(self) -> None:
		# x is complete at depth 2 (worth 1.5), but nothing beat it, so the
		# completed iteration's result stays.
		result = self.make(7)

		assert result.best_move == TreeMove("x")
		assert result.score == 1.0
		assert result.statistics.completed_depth == 1

	def test_a_better_move_found_after_the_previous_best_is_used(
		self,
	) -> None:
		# y (4) is complete at depth 2 and beats x (1.5).
		result = self.make(9)

		assert result.completed is False
		assert result.best_move == TreeMove("y")
		assert result.score == 4.0

	def test_the_completed_depth_still_names_the_finished_iteration(
		self,
	) -> None:
		statistics = self.make(9).statistics

		assert statistics.completed_depth == 1
		assert statistics.iterations_completed == 1

	def test_a_worse_move_does_not_replace_it(self) -> None:
		# z (2) is complete at depth 2 as well, but y is better.
		result = self.make(10)

		assert result.best_move == TreeMove("y")
		assert result.score == 4.0

	def test_the_finished_search_agrees(self) -> None:
		result = self.make(11)

		assert result.completed is True
		assert result.best_move == TreeMove("y")
		assert result.score == 4.0
		assert result.statistics.completed_depth == 2


class TestDeepeningTimeLimit:
	def test_the_time_limit_stops_between_iterations(
		self,
		game: TreeGame,
	) -> None:
		# The first iteration is done after three nodes. The fifth check
		# sees time 5, the deadline, while the second iteration is at
		# its second position.
		result = make_search(
			game,
			2,
			time_limit_seconds=5.0,
			clock=TickingClock(),
		).search(game.initial_state())

		assert result.statistics.nodes_visited == 4
		assert result.termination_reason is SearchTerminationReason.TIME_LIMIT
		assert result.best_move == TreeMove("a")
		assert result.score == 0.0
		assert result.statistics.completed_depth == 1

	def test_time_limits_make_deepening_an_anytime_search(
		self,
		game: TreeGame,
	) -> None:
		# A fixed depth 2 search with the same limit has no completed
		# root move; deepening has a finished depth 1 iteration.
		fixed = make_search(
			game,
			2,
			deepening=False,
			time_limit_seconds=3.0,
			clock=TickingClock(),
		).search(game.initial_state())

		assert fixed.score is None

		game = TreeGame(SHALLOW_TREE, SHALLOW_SCORES)
		deepened = make_search(
			game,
			2,
			time_limit_seconds=5.0,
			clock=TickingClock(),
		).search(game.initial_state())

		assert deepened.score == 0.0


class CancelAfterEvaluations(TableEvaluator):
	"""Evaluator that sets an event after a number of evaluations."""

	def __init__(self, event: Event, after: int, **kwargs) -> None:
		super().__init__(**kwargs)

		self.event = event
		self.after = after

	def evaluate(self, state, player, outcome, ply, depth) -> float:
		score = super().evaluate(state, player, outcome, ply, depth)

		if len(self.evaluations) == self.after:
			self.event.set()

		return score


class TestDeepeningCancellation:
	def test_cancellation_returns_the_last_completed_iteration(
		self,
		game: TreeGame,
	) -> None:
		# Depth 1 evaluates a and b. Depth 2 evaluates a1 and a2, so "a"
		# is complete when the event is set; the next position is refused.
		event = Event()
		evaluator = CancelAfterEvaluations(
			event,
			after=4,
			terminal_scores=game.scores,
		)

		result = make_search(
			game,
			2,
			cancellation_event=event,
			evaluator=evaluator,
		).search(game.initial_state())

		assert result.termination_reason is SearchTerminationReason.CANCELLED
		assert result.statistics.nodes_visited == 7
		assert result.best_move == TreeMove("a")
		assert result.score == 0.0
		assert result.statistics.completed_depth == 1

	def test_an_event_that_is_set_in_advance_falls_back(
		self,
		game: TreeGame,
	) -> None:
		event = Event()
		event.set()

		result = make_search(game, 2, cancellation_event=event).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 0
		assert result.best_move == TreeMove("a")
		assert result.score is None


class TestDeepeningWithATable:
	def test_the_table_is_shared_by_all_iterations(
		self,
		deep_game: TreeGame,
	) -> None:
		table = TranspositionTable()

		result = make_search(
			deep_game,
			3,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=table,
		).search(deep_game.initial_state())

		assert result.statistics.transposition_table_size == len(table)
		assert len(table) > 0

	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("tracking", [False, True])
	@pytest.mark.parametrize("node_limit", range(1, 30))
	def test_a_table_filled_by_an_interrupted_search_stays_correct(
		self,
		alpha_beta: bool,
		tracking: bool,
		node_limit: int,
		deep_game: TreeGame,
	) -> None:
		def build(table, **limits) -> Minimax:
			return make_search(
				deep_game,
				3,
				alpha_beta=alpha_beta,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=table,
				**limits,
			)

		fresh = build(TranspositionTable(dependency_tracking=tracking)).search(
			deep_game.initial_state()
		)

		table = TranspositionTable(dependency_tracking=tracking)

		build(table, node_limit=node_limit).search(deep_game.initial_state())
		resumed = build(table).search(deep_game.initial_state())

		assert resumed.score == fresh.score
		assert resumed.best_move == fresh.best_move
		assert resumed.completed is True

	@pytest.mark.parametrize("node_limit", range(1, 30))
	def test_the_state_is_restored_after_every_interruption(
		self,
		node_limit: int,
		deep_game: TreeGame,
	) -> None:
		state = deep_game.initial_state()

		make_search(deep_game, 3, node_limit=node_limit).search(state)

		assert state == deep_game.initial_state()
		assert sorted(deep_game.made) == sorted(deep_game.unmade)
