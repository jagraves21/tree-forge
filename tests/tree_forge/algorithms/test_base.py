from unittest.mock import patch

import pytest

from tree_forge.algorithms import minimax as minimax_module
from tree_forge.algorithms._base import (
	_Counters,
	_Node,
	_SearchInterrupted,
	_TreeSearch,
)
from tree_forge.algorithms.minimax import Minimax
from tree_forge.caching import TranspositionTable
from tree_forge.core.models import (
	SearchLimits,
	SearchTerminationReason,
)

from .conftest import (
	InvalidMoveOrdering,
	ReversingMoveOrdering,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
)


class FixedSearch(_TreeSearch):
	"""Minimal algorithm that records how the base class calls it."""

	def __init__(self, *arguments, **keywords) -> None:
		super().__init__(*arguments, **keywords)

		self.calls = []

	def _search_root(self, state, root_depth, context):
		self.calls.append((state, root_depth))

		counters = context.counters

		counters.nodes = 5
		counters.leaves = 3
		counters.terminals = 1
		counters.cutoffs = 2
		counters.max_ply = 4

		return _Node(1.5, False, TreeMove("a"))


class TestTreeSearchContract:
	def test_the_base_class_cannot_be_instantiated(
		self,
		game: TreeGame,
	) -> None:
		with pytest.raises(TypeError):
			_TreeSearch(game)

	def test_minimax_is_built_on_the_base_class(self) -> None:
		assert issubclass(Minimax, _TreeSearch)

	def test_the_base_class_is_not_exported(self) -> None:
		import tree_forge.algorithms as algorithms

		assert "_TreeSearch" not in algorithms.__all__
		assert not hasattr(minimax_module, "perf_counter")


class TestTreeSearchConfiguration:
	def test_defaults(self, game: TreeGame) -> None:
		search = FixedSearch(game)

		assert search.game is game
		assert search.limits == SearchLimits()
		assert search.alpha_beta is False
		assert search.canonicalizer is None
		assert search.transposition_table is None
		assert search.move_ordering is None
		assert search.evaluator is not None

	def test_a_table_requires_a_canonicalizer(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="canonicalizer"):
			FixedSearch(game, transposition_table=TranspositionTable())

	def test_a_canonicalizer_creates_a_table(self, game: TreeGame) -> None:
		search = FixedSearch(game, canonicalizer=TreeCanonicalizer())

		assert isinstance(search.transposition_table, TranspositionTable)

	def test_a_supplied_table_is_used(self, game: TreeGame) -> None:
		table = TranspositionTable()

		search = FixedSearch(
			game,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=table,
		)

		assert search.transposition_table is table


class TestTreeSearchResult:
	def test_the_root_is_searched_to_the_depth_limit(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(game, limits=SearchLimits(max_depth=3))
		state = game.initial_state()

		search.search(state)

		assert search.calls == [(state, 3)]

	def test_an_unlimited_depth_is_passed_on_as_none(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(game, limits=SearchLimits(max_depth=None))
		state = game.initial_state()

		search.search(state)

		assert search.calls == [(state, None)]

	def test_the_result_reports_the_root_node(self, game: TreeGame) -> None:
		result = FixedSearch(game).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score == 1.5
		assert result.completed is True
		assert result.termination_reason is SearchTerminationReason.COMPLETED

	def test_the_statistics_are_built_from_the_counters(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(
			game,
			alpha_beta=True,
			limits=SearchLimits(max_depth=3),
		)

		statistics = search.search(game.initial_state()).statistics

		assert statistics.nodes_visited == 5
		assert statistics.leaf_nodes == 3
		assert statistics.terminal_nodes == 1
		assert statistics.cutoffs == 2
		assert statistics.max_ply_reached == 4
		assert statistics.completed_depth == 3
		assert statistics.iterations_completed is None

	def test_cutoffs_are_not_measured_without_alpha_beta(
		self,
		game: TreeGame,
	) -> None:
		statistics = FixedSearch(game).search(game.initial_state()).statistics

		assert statistics.cutoffs is None

	def test_table_statistics_are_not_measured_without_a_table(
		self,
		game: TreeGame,
	) -> None:
		statistics = FixedSearch(game).search(game.initial_state()).statistics

		assert statistics.transposition_table_hits is None
		assert statistics.transposition_table_stores is None
		assert statistics.transposition_table_invalidations is None
		assert statistics.transposition_table_refreshes is None
		assert statistics.transposition_table_size is None

	def test_table_statistics_are_measured_with_a_table(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(game, canonicalizer=TreeCanonicalizer())

		statistics = search.search(game.initial_state()).statistics

		assert statistics.transposition_table_hits == 0
		assert statistics.transposition_table_stores == 0
		assert statistics.transposition_table_size == 0
		assert statistics.transposition_table_invalidations is None
		assert statistics.transposition_table_refreshes is None

	def test_dependency_statistics_need_dependency_tracking(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(
			game,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=TranspositionTable(dependency_tracking=True),
		)

		statistics = search.search(game.initial_state()).statistics

		assert statistics.transposition_table_invalidations == 0
		assert statistics.transposition_table_refreshes == 0

	def test_elapsed_time_is_measured_once_around_the_search(
		self,
		game: TreeGame,
	) -> None:
		with patch(
			"tree_forge.algorithms._base.perf_counter",
			side_effect=[10.0, 12.5],
		):
			result = FixedSearch(game).search(game.initial_state())

		assert result.statistics.elapsed_time_seconds == 2.5


class TestTreeSearchMoveOrdering:
	def moves(self, game: TreeGame):
		return game.legal_moves(game.initial_state())

	def test_without_an_ordering_the_moves_keep_their_order(
		self,
		game: TreeGame,
	) -> None:
		search = FixedSearch(game)
		state = game.initial_state()
		moves = self.moves(game)

		assert search._order_moves(state, moves, 1) == list(moves)

	def test_an_ordering_rearranges_the_moves(self, game: TreeGame) -> None:
		search = FixedSearch(game, move_ordering=ReversingMoveOrdering())
		state = game.initial_state()
		moves = self.moves(game)

		assert search._order_moves(state, moves, 1) == list(reversed(moves))

	@pytest.mark.parametrize(
		"mode",
		["add", "omit", "duplicate", "substitute"],
	)
	def test_an_ordering_must_not_change_the_moves(
		self,
		game: TreeGame,
		mode: str,
	) -> None:
		search = FixedSearch(game, move_ordering=InvalidMoveOrdering(mode))
		state = game.initial_state()

		with pytest.raises(ValueError, match="MoveOrdering"):
			search._order_moves(state, self.moves(game), 1)


class TestCounters:
	def test_every_counter_starts_at_zero(self) -> None:
		counters = _Counters()

		assert [getattr(counters, name) for name in _Counters.__slots__] == (
			[0] * len(_Counters.__slots__)
		)


class InterruptedSearch(FixedSearch):
	"""Algorithm that reports some progress and is then stopped."""

	def __init__(
		self,
		*arguments,
		reason=SearchTerminationReason.NODE_LIMIT,
		best_move=None,
		best_score=None,
		**keywords,
	) -> None:
		super().__init__(*arguments, **keywords)

		self.reason = reason
		self.progress = (best_move, best_score)

	def _search_root(self, state, root_depth, context):
		context.counters.nodes = 5
		context.counters.max_ply = 2
		context.best_move, context.best_score = self.progress

		raise _SearchInterrupted(self.reason)


class TestTreeSearchInterruption:
	def test_the_best_move_so_far_is_returned_with_its_score(
		self,
		game: TreeGame,
	) -> None:
		search = InterruptedSearch(
			game,
			best_move=TreeMove("b"),
			best_score=2.0,
		)

		result = search.search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score == 2.0

	@pytest.mark.parametrize(
		"reason",
		[
			SearchTerminationReason.TIME_LIMIT,
			SearchTerminationReason.NODE_LIMIT,
			SearchTerminationReason.CANCELLED,
		],
	)
	def test_the_result_is_incomplete_and_names_the_reason(
		self,
		game: TreeGame,
		reason: SearchTerminationReason,
	) -> None:
		search = InterruptedSearch(game, reason=reason)

		result = search.search(game.initial_state())

		assert result.completed is False
		assert result.termination_reason is reason

	def test_without_progress_the_first_legal_move_is_returned(
		self,
		game: TreeGame,
	) -> None:
		result = InterruptedSearch(game).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score is None

	def test_without_progress_the_first_ranked_move_is_returned(
		self,
		game: TreeGame,
	) -> None:
		search = InterruptedSearch(game, move_ordering=ReversingMoveOrdering())

		result = search.search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score is None

	def test_a_position_without_moves_has_no_fallback_move(self) -> None:
		game = TreeGame({}, {})

		result = InterruptedSearch(game).search(game.initial_state())

		assert result.best_move is None
		assert result.score is None

	def test_the_statistics_come_from_the_counters(
		self,
		game: TreeGame,
	) -> None:
		search = InterruptedSearch(game, limits=SearchLimits(max_depth=3))

		statistics = search.search(game.initial_state()).statistics

		assert statistics.nodes_visited == 5
		assert statistics.max_ply_reached == 2
		assert statistics.completed_depth is None

	def test_the_state_is_left_alone(self, game: TreeGame) -> None:
		state = game.initial_state()

		InterruptedSearch(game).search(state)

		assert state == game.initial_state()


class CheckingSearch(FixedSearch):
	"""Algorithm that asks the budget once and then finishes."""

	def _search_root(self, state, root_depth, context):
		context.budget.check(context.counters.nodes)

		return super()._search_root(state, root_depth, context)


class TestTreeSearchClock:
	def test_the_default_clock_is_the_system_clock(
		self,
		game: TreeGame,
	) -> None:
		assert FixedSearch(game).clock is None

	def test_the_clock_measures_the_elapsed_time(
		self,
		game: TreeGame,
	) -> None:
		times = iter([10.0, 13.0])
		search = FixedSearch(game, clock=lambda: next(times))

		result = search.search(game.initial_state())

		assert result.statistics.elapsed_time_seconds == 3.0

	def test_the_clock_measures_the_time_limit(self, game: TreeGame) -> None:
		# The search starts at 10, so the deadline is 15. The budget
		# check reads 16.
		times = iter([10.0, 16.0, 17.0])
		search = CheckingSearch(
			game,
			limits=SearchLimits(max_depth=2, time_limit_seconds=5.0),
			clock=lambda: next(times),
		)

		result = search.search(game.initial_state())

		assert result.termination_reason is SearchTerminationReason.TIME_LIMIT
		assert result.statistics.elapsed_time_seconds == 7.0

	def test_a_time_limit_that_is_not_reached_lets_the_search_finish(
		self,
		game: TreeGame,
	) -> None:
		times = iter([10.0, 11.0, 12.0])
		search = CheckingSearch(
			game,
			limits=SearchLimits(max_depth=2, time_limit_seconds=5.0),
			clock=lambda: next(times),
		)

		result = search.search(game.initial_state())

		assert result.completed is True
		assert result.statistics.elapsed_time_seconds == 2.0
