"""Tests for the beam of Minimax and Negamax.

With beam_width, a position only searches the moves that the move
ordering ranks first. The searches are then inexact on purpose, so most
of these tests compare searches that have to agree anyway: the two
algorithms with each other, a wide beam with no beam, and a beam with
and without alpha-beta pruning, which only skips work inside the
selection and so cannot change its result.
"""

from collections.abc import Sequence

import pytest

from tree_forge.algorithms.minimax import Minimax
from tree_forge.algorithms.negamax import Negamax
from tree_forge.caching import TranspositionTable
from tree_forge.core.interfaces import MoveOrdering
from tree_forge.core.models import SearchTerminationReason

from .conftest import (
	InvalidMoveOrdering,
	ReversingMoveOrdering,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
	TreeState,
)
from .test_negamax import (
	TREES,
	ZeroSumEvaluator,
	build,
	comparable,
	make_game,
	values_for,
)

BOTH = [Minimax, Negamax]


class FixedMoveOrdering(MoveOrdering[TreeState, TreeMove, int]):
	"""Prefer moves in the order of a list of destinations."""

	def __init__(self, order: Sequence[str]) -> None:
		self.order = list(order)

	def order_moves(
		self,
		state: TreeState,
		moves: Sequence[TreeMove],
		player: int,
	) -> Sequence[TreeMove]:
		def position(move: TreeMove) -> int:
			if move.destination in self.order:
				return self.order.index(move.destination)

			return len(self.order)

		return sorted(moves, key=position)


def three_game(scores=None) -> TreeGame:
	tree, default_scores = TREES["three"]

	return TreeGame(tree, scores if scores is not None else default_scores)


def search_of(cls, game: TreeGame, width, depth=2, **kwargs):
	return build(cls, game, depth, beam_width=width, **kwargs)


class TestBeamWidthValidation:
	@pytest.mark.parametrize("cls", BOTH)
	def test_there_is_no_beam_by_default(
		self,
		cls,
		game: TreeGame,
	) -> None:
		assert cls(game).beam_width is None

	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("width", [1, 2, 100])
	def test_a_positive_width_is_accepted(
		self,
		cls,
		game: TreeGame,
		width: int,
	) -> None:
		assert cls(game, beam_width=width).beam_width == width

	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("width", [0, -1, -100, 2.5, True, "3"])
	def test_any_other_width_is_rejected(
		self,
		cls,
		game: TreeGame,
		width,
	) -> None:
		with pytest.raises(ValueError, match="positive integer"):
			cls(game, beam_width=width)

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_canonicalizer_is_rejected(
		self,
		cls,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="Beam search cannot"):
			cls(game, beam_width=2, canonicalizer=TreeCanonicalizer())

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_transposition_table_is_rejected(
		self,
		cls,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="Beam search cannot"):
			cls(
				game,
				beam_width=2,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=TranspositionTable(),
			)

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_table_without_a_canonicalizer_is_still_an_error(
		self,
		cls,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="Beam search cannot"):
			cls(game, beam_width=2, transposition_table=TranspositionTable())

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_search_without_a_beam_still_accepts_a_table(
		self,
		cls,
		game: TreeGame,
	) -> None:
		cls(
			game,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=TranspositionTable(),
		)


class TestBeamSelection:
	@pytest.mark.parametrize("cls", BOTH)
	def test_only_the_best_ranked_move_is_searched_with_a_beam_of_one(
		self,
		cls,
		game: TreeGame,
	) -> None:
		# Reversed, "b" ranks first at the root and "b2" ranks first below.
		search = search_of(cls, game, 1, move_ordering=ReversingMoveOrdering())

		result = search.search(game.initial_state())

		assert game.made == ["b", "b2"]
		assert result.best_move == TreeMove("b")
		assert result.score == 9.0
		assert result.statistics.nodes_visited == 3

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_beam_is_not_exact(self, cls, game: TreeGame) -> None:
		# Without a beam the best move is "a", worth 3.
		exact = build(cls, game, move_ordering=ReversingMoveOrdering()).search(
			game.initial_state()
		)

		assert exact.best_move == TreeMove("a")
		assert exact.score == 3.0

	@pytest.mark.parametrize("cls", BOTH)
	def test_without_a_move_ordering_the_beam_keeps_the_first_moves(
		self,
		cls,
		game: TreeGame,
	) -> None:
		search_of(cls, game, 1).search(game.initial_state())

		assert game.made == ["a", "a1"]

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_kept_moves_are_the_best_ranked_ones(self, cls) -> None:
		game = three_game()
		ordering = FixedMoveOrdering(["x", "z", "y"])

		result = search_of(cls, game, 2, move_ordering=ordering).search(
			game.initial_state()
		)

		# "y" is the best move (worth 4) but ranks last, so it is dropped.
		assert game.made == ["x", "x1", "z", "z1"]
		assert result.best_move == TreeMove("z")
		assert result.score == 2.0

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_wider_beam_finds_the_dropped_move(self, cls) -> None:
		game = three_game()
		ordering = FixedMoveOrdering(["x", "z", "y"])

		result = search_of(cls, game, 3, move_ordering=ordering).search(
			game.initial_state()
		)

		assert result.best_move == TreeMove("y")
		assert result.score == 4.0

	@pytest.mark.parametrize("cls", BOTH)
	def test_equal_moves_are_decided_by_their_rank(self, cls) -> None:
		game = TreeGame(*TREES["tie"])
		ordering = FixedMoveOrdering(["z", "y", "x"])

		result = search_of(cls, game, 2, move_ordering=ordering).search(
			game.initial_state()
		)

		assert result.best_move == TreeMove("z")
		assert result.score == 2.0

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_beam_applies_at_every_position(self, cls, deep_game) -> None:
		search_of(cls, deep_game, 1, 3).search(deep_game.initial_state())

		# One move at each of the three plies.
		assert len(deep_game.made) == 3

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_search_visits_fewer_nodes(self, cls, deep_game) -> None:
		full = build(cls, deep_game, 3).search(deep_game.initial_state())

		other = TreeGame(*TREES["deep"])
		beam = search_of(cls, other, 1, 3).search(other.initial_state())

		assert beam.statistics.nodes_visited < full.statistics.nodes_visited

	@pytest.mark.parametrize("cls", BOTH)
	def test_an_invalid_move_ordering_is_still_rejected(
		self,
		cls,
		game: TreeGame,
	) -> None:
		search = search_of(
			cls,
			game,
			1,
			move_ordering=InvalidMoveOrdering("omit"),
		)

		with pytest.raises(ValueError, match="MoveOrdering"):
			search.search(game.initial_state())

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_game_is_left_as_it_was(self, cls, game: TreeGame) -> None:
		state = game.initial_state()

		search_of(cls, game, 1, alpha_beta=True).search(state)

		assert state == game.initial_state()
		assert sorted(game.made) == sorted(game.unmade)


class TestWideBeamEqualsNoBeam:
	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3, None])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("ordering", [False, True])
	def test_the_searches_are_the_same(
		self,
		cls,
		tree: str,
		depth,
		alpha_beta: bool,
		ordering: bool,
	) -> None:
		results = []

		for width in (None, 3):
			game = make_game(tree)
			search = build(
				cls,
				game,
				depth,
				values=values_for(TREES[tree][0]),
				alpha_beta=alpha_beta,
				beam_width=width,
				move_ordering=ReversingMoveOrdering() if ordering else None,
			)

			results.append((comparable(search.search(game.initial_state())), game.made))

		assert results[1] == results[0]

	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("tree", sorted(TREES))
	def test_iterative_deepening_is_the_same(self, cls, tree: str) -> None:
		results = []

		for width in (None, 3):
			game = make_game(tree)
			search = build(
				cls,
				game,
				3,
				alpha_beta=True,
				beam_width=width,
				iterative_deepening=True,
			)

			results.append(comparable(search.search(game.initial_state())))

		assert results[1] == results[0]


class TestBeamAndAlphaBeta:
	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3, None])
	@pytest.mark.parametrize("width", [1, 2])
	@pytest.mark.parametrize("ordering", [False, True])
	@pytest.mark.parametrize("deepening", [False, True])
	def test_pruning_does_not_change_the_result(
		self,
		cls,
		tree: str,
		depth,
		width: int,
		ordering: bool,
		deepening: bool,
	) -> None:
		# Iterative deepening without a depth limit needs another limit.
		limits = {"node_limit": 10_000} if deepening and depth is None else {}

		outcomes = []
		nodes = []

		for alpha_beta in (False, True):
			game = make_game(tree)
			search = build(
				cls,
				game,
				depth,
				values=values_for(TREES[tree][0]),
				alpha_beta=alpha_beta,
				beam_width=width,
				iterative_deepening=deepening,
				move_ordering=ReversingMoveOrdering() if ordering else None,
				**limits,
			)

			result = search.search(game.initial_state())

			outcomes.append((result.best_move, result.score))
			nodes.append(result.statistics.nodes_visited)

		assert outcomes[1] == outcomes[0]

		# Pruning saves work within one iteration. Over several it may not,
		# because without pruning a solved root ends iterative deepening
		# early, and with pruning the root is never reported as solved.
		if not deepening:
			assert nodes[1] <= nodes[0]


class TestBeamMinimaxEqualsNegamax:
	@pytest.mark.parametrize("tree", sorted(TREES))
	@pytest.mark.parametrize("depth", [1, 2, 3, None])
	@pytest.mark.parametrize("width", [1, 2])
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("ordering", [False, True])
	def test_the_searches_are_the_same(
		self,
		tree: str,
		depth,
		width: int,
		alpha_beta: bool,
		ordering: bool,
	) -> None:
		results = []

		for cls in BOTH:
			game = make_game(tree)
			search = build(
				cls,
				game,
				depth,
				values=values_for(TREES[tree][0]),
				alpha_beta=alpha_beta,
				beam_width=width,
				move_ordering=ReversingMoveOrdering() if ordering else None,
			)

			results.append((comparable(search.search(game.initial_state())), game.made))

		assert results[1] == results[0]

	@pytest.mark.parametrize("tree", ["shallow", "deep", "three"])
	@pytest.mark.parametrize("node_limit", range(1, 12))
	@pytest.mark.parametrize("deepening", [False, True])
	def test_interrupted_searches_are_the_same(
		self,
		tree: str,
		node_limit: int,
		deepening: bool,
	) -> None:
		results = []

		for cls in BOTH:
			game = make_game(tree)
			search = build(
				cls,
				game,
				3,
				values=values_for(TREES[tree][0]),
				alpha_beta=True,
				beam_width=2,
				node_limit=node_limit,
				iterative_deepening=deepening,
			)

			results.append(comparable(search.search(game.initial_state())))

		assert results[1] == results[0]


class TestBeamSolved:
	"""A position whose moves were dropped is never proven.

	Iterative deepening stops early when the root is solved, so it shows
	whether the root counts as solved.
	"""

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_beam_that_drops_nothing_still_proves_the_result(
		self,
		cls,
		game: TreeGame,
	) -> None:
		result = search_of(
			cls,
			game,
			2,
			5,
			iterative_deepening=True,
		).search(game.initial_state())

		assert result.statistics.iterations_completed == 2
		assert result.statistics.completed_depth == 2

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_beam_that_drops_moves_proves_nothing(
		self,
		cls,
		game: TreeGame,
	) -> None:
		result = search_of(
			cls,
			game,
			1,
			4,
			iterative_deepening=True,
		).search(game.initial_state())

		assert result.statistics.iterations_completed == 4
		assert result.statistics.completed_depth == 4

	@pytest.mark.parametrize("cls", BOTH)
	def test_a_dropped_move_deep_in_the_tree_prevents_a_proof(
		self,
		cls,
		deep_game: TreeGame,
	) -> None:
		# Two moves everywhere in the deep tree. A beam of two keeps all
		# of them, a beam of one drops half at every position.
		wide = search_of(
			cls,
			deep_game,
			2,
			6,
			iterative_deepening=True,
		).search(deep_game.initial_state())

		other = TreeGame(*TREES["deep"])
		narrow = search_of(
			cls,
			other,
			1,
			6,
			iterative_deepening=True,
		).search(other.initial_state())

		assert wide.statistics.iterations_completed < 6
		assert narrow.statistics.iterations_completed == 6


class TestBeamLimits:
	@pytest.mark.parametrize("cls", BOTH)
	@pytest.mark.parametrize("node_limit", [1, 2])
	def test_the_node_limit_is_exact(
		self,
		cls,
		game: TreeGame,
		node_limit: int,
	) -> None:
		result = search_of(
			cls,
			game,
			1,
			node_limit=node_limit,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.statistics.nodes_visited == node_limit
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	@pytest.mark.parametrize("cls", BOTH)
	def test_the_fallback_is_the_first_move_of_the_beam(
		self,
		cls,
		game: TreeGame,
	) -> None:
		result = search_of(
			cls,
			game,
			1,
			node_limit=2,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score is None

	@pytest.mark.parametrize("cls", BOTH)
	def test_enough_nodes_complete_the_search(
		self,
		cls,
		game: TreeGame,
	) -> None:
		result = search_of(
			cls,
			game,
			1,
			node_limit=3,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.completed is True
		assert result.best_move == TreeMove("b")

	@pytest.mark.parametrize("cls", BOTH)
	def test_deepening_makes_the_beam_an_anytime_search(
		self,
		cls,
		deep_game: TreeGame,
	) -> None:
		result = search_of(
			cls,
			deep_game,
			1,
			3,
			node_limit=5,
			iterative_deepening=True,
		).search(deep_game.initial_state())

		# The first iteration takes two nodes, the second three.
		assert result.statistics.iterations_completed == 2
		assert result.statistics.completed_depth == 2
		assert result.statistics.nodes_visited == 5
