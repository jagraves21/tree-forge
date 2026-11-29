from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Generic, NamedTuple, TypeVar

from ..caching import TranspositionTable
from ..core import (
	Canonicalizer,
	Evaluator,
	Game,
	MoveOrdering,
	SearchLimits,
	SearchResult,
	SearchStatistics,
	SearchTerminationReason,
)


StateT = TypeVar("StateT")
MoveT = TypeVar("MoveT")
PlayerT = TypeVar("PlayerT")
UndoT = TypeVar("UndoT")


def negated(score: float) -> float:
	"""Return the opposite score, without producing a negative zero."""
	return -score + 0.0


class _Node(NamedTuple):
	"""Outcome of searching one position."""

	score: float
	solved: bool
	best_move: object | None


class _Counters:
	"""Mutable counters collected while a search runs."""

	__slots__ = (
		"nodes",
		"leaves",
		"terminals",
		"cutoffs",
		"hits",
		"stores",
		"invalidations",
		"refreshes",
		"max_ply",
	)

	def __init__(self) -> None:
		self.nodes = 0
		self.leaves = 0
		self.terminals = 0
		self.cutoffs = 0
		self.hits = 0
		self.stores = 0
		self.invalidations = 0
		self.refreshes = 0
		self.max_ply = 0


class _SearchInterrupted(Exception):
	"""Raised inside a search when a limit stops it.

	It is caught by _TreeSearch.search() and never reaches the caller.
	Raising it unwinds the recursion: every position that was being
	searched stores nothing, and the finally blocks of the search take
	back the moves that were made, so the game state and the table
	only contain completed work.
	"""

	def __init__(self, reason: SearchTerminationReason) -> None:
		super().__init__(reason.name)

		self.reason = reason


class _SearchBudget:
	"""Decides, position by position, whether a search may go on.

	check() is called before every position is visited, with the number
	of positions visited so far. It raises _SearchInterrupted when the
	search has to stop. When several limits are reached at once, the
	cancellation wins over the node limit, and the node limit over the
	time limit.

	The node limit is exact: a search never visits more positions than
	it allows. The time limit and the cancellation are soft: they are
	noticed when the next position is visited, so a search overshoots
	them by at most the work of one position.

	The deadline is measured with the supplied clock, starting at
	start_time.
	"""

	__slots__ = (
		"limited",
		"_node_limit",
		"_cancellation_event",
		"_deadline",
		"_clock",
	)

	def __init__(
		self,
		limits: SearchLimits,
		clock: Callable[[], float],
		start_time: float,
	) -> None:
		self._node_limit = limits.node_limit
		self._cancellation_event = limits.cancellation_event
		self._clock = clock

		self._deadline = (
			start_time + limits.time_limit_seconds
			if limits.time_limit_seconds is not None
			else None
		)

		# Searches without limits skip the check altogether.
		self.limited = (
			self._node_limit is not None
			or self._cancellation_event is not None
			or self._deadline is not None
		)

	def check(self, nodes_visited: int) -> None:
		"""Raise _SearchInterrupted if no further position may be visited."""
		event = self._cancellation_event

		if event is not None and event.is_set():
			raise _SearchInterrupted(SearchTerminationReason.CANCELLED)

		if self._node_limit is not None and nodes_visited >= self._node_limit:
			raise _SearchInterrupted(SearchTerminationReason.NODE_LIMIT)

		if self._deadline is not None and self._clock() >= self._deadline:
			raise _SearchInterrupted(SearchTerminationReason.TIME_LIMIT)


class _SearchContext:
	"""Everything an algorithm shares with the base class during a search.

	counters and budget are used by the algorithm to count the positions
	it visits and to stop when a limit is reached. The algorithm also
	reports the best root move it has found so far in best_move and
	best_score, so that an interrupted search can still return it. Both
	stay None until the first root move has been searched completely.
	"""

	__slots__ = ("counters", "budget", "best_move", "best_score")

	def __init__(self, counters: _Counters, budget: _SearchBudget) -> None:
		self.counters = counters
		self.budget = budget
		self.best_move: object | None = None
		self.best_score: float | None = None


class _TreeSearch(ABC, Generic[StateT, MoveT, PlayerT, UndoT]):
	"""Skeleton shared by the tree search algorithms.

	The base class owns everything around the recursion: the
	configuration, the validation of the move ordering, the counters,
	the search limits and the construction of the result and its
	statistics. A concrete algorithm only implements _search_root(),
	which searches the root position to a given depth and returns the
	node it found.

	Scores are from the perspective of the player to move at the root.

	The limits of the search (a time limit, a node limit and a
	cancellation event) are enforced through the context that is passed
	to _search_root(). A search that a limit stops early returns an
	incomplete result: the best root move found so far with its score,
	or, if no root move has been searched completely, the move that the
	move ordering ranks first, without a score. Its termination reason
	says which limit stopped it.

	The clock measures the elapsed time and the time limit. It defaults
	to time.perf_counter and can be replaced, for example to test time
	limits without waiting.
	"""

	def __init__(
		self,
		game: Game[StateT, MoveT, PlayerT, UndoT],
		evaluator: Evaluator[StateT, PlayerT] | None = None,
		limits: SearchLimits | None = None,
		alpha_beta: bool = False,
		canonicalizer: Canonicalizer[StateT, MoveT] | None = None,
		transposition_table: TranspositionTable[MoveT] | None = None,
		move_ordering: MoveOrdering[StateT, MoveT, PlayerT] | None = None,
		clock: Callable[[], float] | None = None,
	) -> None:
		if transposition_table is not None and canonicalizer is None:
			raise ValueError(
				"A canonicalizer is required when using a transposition table"
			)

		self.game = game
		self.evaluator = evaluator if evaluator is not None else Evaluator()
		self.limits = limits or SearchLimits()
		self.alpha_beta = alpha_beta
		self.canonicalizer = canonicalizer

		if canonicalizer is not None:
			self.transposition_table = (
				transposition_table
				if transposition_table is not None
				else TranspositionTable()
			)
		else:
			self.transposition_table = None

		self.move_ordering = move_ordering
		self.clock = clock

	def search(self, state: StateT) -> SearchResult[MoveT]:
		"""Find the best move for the current player."""
		clock = self.clock if self.clock is not None else perf_counter
		start_time = clock()

		context = _SearchContext(
			_Counters(),
			_SearchBudget(self.limits, clock, start_time),
		)

		root_depth = self.limits.max_depth

		try:
			result = self._search_root(state, root_depth, context)
		except _SearchInterrupted as interruption:
			return self._interrupted_result(
				state,
				context,
				interruption.reason,
				start_time,
				clock,
			)

		return SearchResult(
			best_move=result.best_move,
			score=result.score,
			statistics=self._statistics(
				context.counters,
				root_depth,
				start_time,
				clock,
			),
			termination_reason=SearchTerminationReason.COMPLETED,
		)

	@abstractmethod
	def _search_root(
		self,
		state: StateT,
		root_depth: int | None,
		context: _SearchContext,
	) -> _Node:
		"""Search the root position to the given depth.

		Implementations count the positions they visit in
		context.counters, call context.budget.check() before visiting
		each position when context.budget.limited is true, and report
		the best root move found so far in context.best_move and
		context.best_score. They return the root's score, whether it
		is solved, and its best move.
		"""
		raise NotImplementedError

	def _interrupted_result(
		self,
		state: StateT,
		context: _SearchContext,
		reason: SearchTerminationReason,
		start_time: float,
		clock: Callable[[], float],
	) -> SearchResult[MoveT]:
		"""Build the result of a search that a limit stopped early.

		The best root move found so far is returned with its score.
		Without one, the first move of the move ordering is returned
		with no score, so that a position with legal moves always gets a
		move.
		"""
		best_move = context.best_move
		score = context.best_score

		if best_move is None:
			moves = self.game.legal_moves(state)

			best_move = (
				self._order_moves(
					state,
					moves,
					self.game.current_player(state),
				)[0]
				if moves
				else None
			)
			score = None

		return SearchResult(
			best_move=best_move,
			score=score,
			statistics=self._statistics(
				context.counters,
				None,
				start_time,
				clock,
			),
			completed=False,
			termination_reason=reason,
		)

	def _statistics(
		self,
		counters: _Counters,
		completed_depth: int | None,
		start_time: float,
		clock: Callable[[], float],
	) -> SearchStatistics:
		"""Convert the counters of a search into its statistics.

		Statistics that were not measured, such as cutoffs without
		alpha-beta pruning or table statistics without a table, are
		None.
		"""
		table = self.transposition_table
		tracking = table is not None and table.dependency_tracking

		return SearchStatistics(
			nodes_visited=counters.nodes,
			leaf_nodes=counters.leaves,
			terminal_nodes=counters.terminals,
			cutoffs=counters.cutoffs if self.alpha_beta else None,
			transposition_table_hits=(
				counters.hits if table is not None else None
			),
			transposition_table_stores=(
				counters.stores if table is not None else None
			),
			transposition_table_invalidations=(
				counters.invalidations if tracking else None
			),
			transposition_table_refreshes=(
				counters.refreshes if tracking else None
			),
			transposition_table_size=(
				len(table) if table is not None else None
			),
			iterations_completed=None,
			elapsed_time_seconds=clock() - start_time,
			completed_depth=completed_depth,
			max_ply_reached=counters.max_ply,
		)

	def _order_moves(
		self,
		state: StateT,
		moves: Sequence[MoveT],
		player: PlayerT,
	) -> list[MoveT]:
		"""Return the legal moves in the move ordering's preferred order.

		The ordering may only rearrange the moves it was given.
		"""
		ordered = list(moves)

		if self.move_ordering is None:
			return ordered

		ordered = list(
			self.move_ordering.order_moves(
				state,
				ordered,
				player,
			)
		)

		# Validate that ordering only rearranged the original moves.
		remaining = list(moves)

		if len(ordered) != len(remaining):
			raise ValueError(
				"MoveOrdering must not add or omit legal moves"
			)

		for move in ordered:
			try:
				index = remaining.index(move)
			except ValueError as error:
				raise ValueError(
					"MoveOrdering must not add or omit legal moves"
				) from error

			remaining.pop(index)

		return ordered
