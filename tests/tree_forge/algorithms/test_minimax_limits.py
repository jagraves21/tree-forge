"""Tests for the search limits of Minimax.

The expected node counts are derived by hand from the tree doubles. With
depth 2 on the shallow tree the nodes are visited in this order:

	1 root, 2 a, 3 a1, 4 a2, 5 b, 6 b1, 7 b2

Without alpha-beta pruning all seven are visited. With alpha-beta
pruning b2 is cut off, because b1 already proves that "b" is worse than
"a", so six are visited.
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
	ReversingMoveOrdering,
	TableEvaluator,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
)


class TickingClock:
	"""Clock that advances one second every time it is read.

	The search reads it once to start, then once for every position it
	is about to visit, so the check of the k-th position sees time k.
	"""

	def __init__(self) -> None:
		self.now = -1.0

	def __call__(self) -> float:
		self.now += 1.0

		return self.now


def make_search(game: TreeGame, depth: int | None = 2, **kwargs) -> Minimax:
	limit_names = ("node_limit", "time_limit_seconds", "cancellation_event")
	limits = {name: kwargs.pop(name) for name in limit_names if name in kwargs}

	kwargs.setdefault("evaluator", TableEvaluator(terminal_scores=game.scores))

	return Minimax(
		game,
		limits=SearchLimits(max_depth=depth, **limits),
		**kwargs,
	)


class TestNodeLimit:
	@pytest.mark.parametrize("node_limit", [1, 2, 3, 4, 5, 6])
	def test_the_search_stops_after_exactly_that_many_nodes(
		self,
		game: TreeGame,
		node_limit: int,
	) -> None:
		result = make_search(game, node_limit=node_limit).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == node_limit
		assert result.completed is False
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	@pytest.mark.parametrize("node_limit", [7, 8, 1000])
	def test_a_limit_the_search_does_not_reach_changes_nothing(
		self,
		game: TreeGame,
		node_limit: int,
	) -> None:
		result = make_search(game, node_limit=node_limit).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 7
		assert result.completed is True
		assert result.termination_reason is SearchTerminationReason.COMPLETED
		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_pruned_nodes_do_not_count_against_the_limit(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, node_limit=6, alpha_beta=True).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 6
		assert result.completed is True

	def test_alpha_beta_search_can_be_stopped_too(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, node_limit=5, alpha_beta=True).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 5
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	def test_a_limit_of_one_visits_only_the_root(self, game: TreeGame) -> None:
		result = make_search(game, node_limit=1).search(game.initial_state())

		assert result.statistics.nodes_visited == 1
		assert result.statistics.max_ply_reached == 0


class TestInterruptedResult:
	def test_the_best_completed_root_move_is_returned_with_its_score(
		self,
		game: TreeGame,
	) -> None:
		# Four nodes are enough to finish "a", which is worth 3.
		result = make_search(game, node_limit=4).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_an_unfinished_root_move_is_not_reported(
		self,
		game: TreeGame,
	) -> None:
		# With six nodes "b" is half searched; only "a" is complete.
		result = make_search(game, node_limit=6).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_a_better_completed_root_move_replaces_a_worse_one(self) -> None:
		# Three root moves worth 1, 4 and 2. The nodes are visited in the
		# order root, x, x1, y, y1, z, z1.
		game = TreeGame(
			{"root": ("x", "y", "z"), "x": ("x1",), "y": ("y1",), "z": ("z1",)},
			{"x1": 1.0, "y1": 4.0, "z1": 2.0},
		)

		def best_after(node_limit: int):
			return make_search(game, node_limit=node_limit).search(
				game.initial_state()
			)

		# Only "x" is complete after four nodes, "y" after five.
		assert (best_after(4).best_move, best_after(4).score) == (
			TreeMove("x"),
			1.0,
		)
		assert (best_after(5).best_move, best_after(5).score) == (
			TreeMove("y"),
			4.0,
		)

		# "z" is worse than "y", so it does not replace it.
		assert (best_after(6).best_move, best_after(6).score) == (
			TreeMove("y"),
			4.0,
		)

	def test_a_deeper_tree_reports_the_first_completed_root_move(
		self,
		deep_game: TreeGame,
	) -> None:
		# The first eight nodes are root, A, A1, A1a, A1b, A2, A2a, A2b,
		# so the ninth node enters "B" and finds "A" complete.
		result = make_search(deep_game, depth=3, node_limit=8).search(
			deep_game.initial_state()
		)

		assert result.best_move == TreeMove("A")
		assert result.score == 5.0

	def test_the_first_ranked_move_is_returned_when_nothing_is_complete(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, node_limit=3).search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score is None

	def test_the_first_ranked_move_follows_the_move_ordering(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(
			game,
			node_limit=2,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score is None

	def test_the_best_so_far_can_be_a_worse_move(self, game: TreeGame) -> None:
		# Reversed, "b" is searched first. It is complete after four nodes
		# and worth 2; the search stops while it is still on "a".
		result = make_search(
			game,
			node_limit=6,
			move_ordering=ReversingMoveOrdering(),
		).search(game.initial_state())

		assert result.best_move == TreeMove("b")
		assert result.score == 2.0

	def test_an_interrupted_search_has_no_completed_depth(
		self,
		game: TreeGame,
	) -> None:
		statistics = make_search(game, node_limit=4).search(
			game.initial_state()
		).statistics

		assert statistics.completed_depth is None
		assert statistics.iterations_completed is None

	def test_the_statistics_cover_the_work_that_was_done(
		self,
		game: TreeGame,
	) -> None:
		statistics = make_search(game, node_limit=4).search(
			game.initial_state()
		).statistics

		assert statistics.nodes_visited == 4
		assert statistics.terminal_nodes == 2
		assert statistics.max_ply_reached == 2

	def test_a_root_without_moves_has_no_move_to_fall_back_on(self) -> None:
		game = TreeGame({}, {})
		search = make_search(game, node_limit=1, evaluator=TableEvaluator())

		result = search.search(game.initial_state())

		# The root is a leaf: it is visited, so the search completes.
		assert result.best_move is None
		assert result.completed is True


class TestStateAfterInterruption:
	@pytest.mark.parametrize("node_limit", range(1, 7))
	def test_the_state_is_restored(
		self,
		game: TreeGame,
		node_limit: int,
	) -> None:
		state = game.initial_state()

		make_search(game, node_limit=node_limit).search(state)

		assert state == game.initial_state()
		assert len(game.made) == len(game.unmade)

	@pytest.mark.parametrize("node_limit", range(1, 7))
	def test_every_move_that_was_made_is_taken_back(
		self,
		game: TreeGame,
		node_limit: int,
	) -> None:
		make_search(game, node_limit=node_limit).search(game.initial_state())

		assert sorted(game.unmade) == sorted(game.made)


class TestTimeLimit:
	def test_the_search_stops_when_the_deadline_is_reached(
		self,
		game: TreeGame,
	) -> None:
		# The check of the third node sees time 3, which is the deadline.
		search = make_search(
			game,
			time_limit_seconds=3.0,
			clock=TickingClock(),
		)

		result = search.search(game.initial_state())

		assert result.statistics.nodes_visited == 2
		assert result.completed is False
		assert result.termination_reason is SearchTerminationReason.TIME_LIMIT

	@pytest.mark.parametrize("time_limit", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
	def test_a_later_deadline_allows_more_nodes(
		self,
		game: TreeGame,
		time_limit: float,
	) -> None:
		search = make_search(
			game,
			time_limit_seconds=time_limit,
			clock=TickingClock(),
		)

		result = search.search(game.initial_state())

		assert result.statistics.nodes_visited == int(time_limit) - 1

	def test_a_deadline_that_is_never_reached_changes_nothing(
		self,
		game: TreeGame,
	) -> None:
		search = make_search(
			game,
			time_limit_seconds=100.0,
			clock=TickingClock(),
		)

		result = search.search(game.initial_state())

		assert result.statistics.nodes_visited == 7
		assert result.completed is True
		assert result.best_move == TreeMove("a")

	def test_the_interrupted_result_is_the_best_so_far(
		self,
		game: TreeGame,
	) -> None:
		# Nodes 1 to 4 are visited, so "a" is complete.
		search = make_search(
			game,
			time_limit_seconds=5.0,
			clock=TickingClock(),
		)

		result = search.search(game.initial_state())

		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_the_elapsed_time_uses_the_clock(self, game: TreeGame) -> None:
		search = make_search(
			game,
			time_limit_seconds=100.0,
			clock=TickingClock(),
		)

		result = search.search(game.initial_state())

		# One read to start, seven checks and one read at the end.
		assert result.statistics.elapsed_time_seconds == 8.0

	def test_a_real_time_limit_that_is_not_reached_completes(
		self,
		game: TreeGame,
	) -> None:
		search = make_search(game, time_limit_seconds=60.0)

		result = search.search(game.initial_state())

		assert result.completed is True


class RecordingCancelEvaluator(TableEvaluator):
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


class TestCancellation:
	def test_an_event_that_is_set_before_the_search_stops_it_at_once(
		self,
		game: TreeGame,
	) -> None:
		event = Event()
		event.set()

		result = make_search(game, cancellation_event=event).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 0
		assert result.completed is False
		assert result.termination_reason is SearchTerminationReason.CANCELLED
		assert result.best_move == TreeMove("a")
		assert result.score is None

	def test_an_event_that_is_set_during_the_search_stops_it(
		self,
		game: TreeGame,
	) -> None:
		# The second evaluation is a2. The next position, "b", is refused.
		event = Event()
		evaluator = RecordingCancelEvaluator(
			event,
			after=2,
			terminal_scores=game.scores,
		)

		result = make_search(
			game,
			cancellation_event=event,
			evaluator=evaluator,
		).search(game.initial_state())

		assert result.statistics.nodes_visited == 4
		assert result.termination_reason is SearchTerminationReason.CANCELLED
		assert result.best_move == TreeMove("a")
		assert result.score == 3.0

	def test_an_event_that_is_never_set_changes_nothing(
		self,
		game: TreeGame,
	) -> None:
		result = make_search(game, cancellation_event=Event()).search(
			game.initial_state()
		)

		assert result.completed is True
		assert result.statistics.nodes_visited == 7

	def test_cancellation_wins_over_a_reached_node_limit(
		self,
		game: TreeGame,
	) -> None:
		event = Event()
		event.set()

		result = make_search(
			game,
			node_limit=1,
			cancellation_event=event,
		).search(game.initial_state())

		assert result.termination_reason is SearchTerminationReason.CANCELLED


class TestSearchesAreIndependent:
	def test_the_limits_start_over_for_every_search(
		self,
		game: TreeGame,
	) -> None:
		search = make_search(game, node_limit=4)

		first = search.search(game.initial_state())
		second = search.search(game.initial_state())

		assert first.statistics.nodes_visited == 4
		assert second.statistics.nodes_visited == 4

	def test_a_search_can_be_finished_after_it_was_interrupted(
		self,
		game: TreeGame,
	) -> None:
		search = make_search(game, node_limit=3)
		interrupted = search.search(game.initial_state())

		search.limits = SearchLimits(max_depth=2)
		finished = search.search(game.initial_state())

		assert interrupted.completed is False
		assert finished.completed is True
		assert finished.score == 3.0


class TestInterruptedSearchesDoNotCorruptTheTable:
	"""A table filled by interrupted searches must stay correct.

	A position only stores its entry when it has been searched
	completely, so everything in the table is true. Searching on with
	the same table has to give the answer a fresh search gives.
	"""

	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("tracking", [False, True])
	@pytest.mark.parametrize("node_limit", range(1, 16))
	def test_a_resumed_search_gives_the_same_answer(
		self,
		alpha_beta: bool,
		tracking: bool,
		node_limit: int,
		deep_game: TreeGame,
	) -> None:
		def build(table, **limits) -> Minimax:
			return make_search(
				deep_game,
				depth=3,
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

	@pytest.mark.parametrize("tracking", [False, True])
	@pytest.mark.parametrize("node_limit", range(1, 12))
	def test_a_resumed_search_over_transpositions_is_correct(
		self,
		tracking: bool,
		node_limit: int,
		transposition_game: TreeGame,
	) -> None:
		def build(table, **limits) -> Minimax:
			return make_search(
				transposition_game,
				depth=3,
				alpha_beta=True,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=table,
				**limits,
			)

		fresh = build(TranspositionTable(dependency_tracking=tracking)).search(
			transposition_game.initial_state()
		)

		table = TranspositionTable(dependency_tracking=tracking)

		build(table, node_limit=node_limit).search(
			transposition_game.initial_state()
		)
		resumed = build(table).search(transposition_game.initial_state())

		assert resumed.score == fresh.score
		assert resumed.best_move == fresh.best_move
