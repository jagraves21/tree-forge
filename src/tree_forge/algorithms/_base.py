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
	it visits and to stop when a limit is reached. Both are shared by
	all the iterations of an iterative deepening search, so the limits
	apply to the search as a whole.

	The algorithm reports its progress at the root so that an
	interrupted search can still return it. best_move and best_score
	are the best root move found so far and its score. first_root_move
	is the first root move that was searched completely. They stay None
	until the first root move has been searched completely.

	preferred_root_move is set by the base class before an iteration. It
	is the best move of the previous iteration, which the algorithm
	searches first at the root.
	"""

	__slots__ = (
		"counters",
		"budget",
		"best_move",
		"best_score",
		"first_root_move",
		"preferred_root_move",
	)

	def __init__(self, counters: _Counters, budget: _SearchBudget) -> None:
		self.counters = counters
		self.budget = budget
		self.best_move: object | None = None
		self.best_score: float | None = None
		self.first_root_move: object | None = None
		self.preferred_root_move: object | None = None

	def begin_iteration(self, preferred_root_move: object | None) -> None:
		"""Forget the progress of the previous iteration."""
		self.best_move = None
		self.best_score = None
		self.first_root_move = None
		self.preferred_root_move = preferred_root_move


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

	With iterative_deepening the root is searched to depth 1, then to
	depth 2, and so on up to the depth limit. All iterations share the
	counters, the limits and the transposition table, and each one
	searches the previous iteration's best move first. The search stops
	early when the root is solved, that is, when its score no longer
	depends on the depth. Without a depth limit, iterative deepening
	runs until a limit stops it, so it requires another limit.

	With beam_width, a position only searches the beam_width moves that
	the move ordering ranks first, and never looks at the others. The
	search is faster, but its scores are no longer exact: a move that
	the ordering ranks low is never considered, however good it is. The
	quality of the result is the quality of the move ordering, and
	without one the beam keeps the first legal moves. A position whose
	moves were dropped is never solved, so a search with a beam is only
	reported as solved where nothing was dropped. Equal root moves are
	still decided by their rank in the move ordering. A beam cannot be
	combined with a transposition table or a canonicalizer, because the
	table assumes that the scores it stores are exact.

	A canonicalizer and a transposition table go together: the
	canonicalizer identifies the positions in the table, and the table
	cannot work without it. Neither is created on the caller's behalf,
	so passing only one of them is an error.

	An iterative deepening search that a limit stops returns the best
	move of its last completed iteration. The unfinished iteration is
	only used when it has already searched the previous best move
	first and then found a better one: that move has beaten the
	previous best at the greater depth.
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
		iterative_deepening: bool = False,
		beam_width: int | None = None,
	) -> None:
		if beam_width is not None:
			if (
				isinstance(beam_width, bool)
				or not isinstance(beam_width, int)
				or beam_width < 1
			):
				raise ValueError("beam_width must be a positive integer")

			if canonicalizer is not None or transposition_table is not None:
				raise ValueError(
					"Beam search cannot be combined with a transposition "
					"table or a canonicalizer, because its scores are not "
					"exact"
				)

		if transposition_table is not None and canonicalizer is None:
			raise ValueError(
				"A canonicalizer is required when using a transposition table"
			)

		if canonicalizer is not None and transposition_table is None:
			raise ValueError(
				"A transposition table is required when using a "
				"canonicalizer, because the canonicalizer only identifies "
				"the positions in the table"
			)

		self.game = game
		self.evaluator = evaluator if evaluator is not None else Evaluator()
		self.limits = limits or SearchLimits()
		self.alpha_beta = alpha_beta
		self.canonicalizer = canonicalizer
		self.transposition_table = transposition_table
		self.move_ordering = move_ordering
		self.clock = clock
		self.iterative_deepening = iterative_deepening
		self.beam_width = beam_width

		self._validate_limits()

	def search(self, state: StateT) -> SearchResult[MoveT]:
		"""Find the best move for the current player."""
		self._validate_limits()

		clock = self.clock if self.clock is not None else perf_counter
		start_time = clock()

		context = _SearchContext(
			_Counters(),
			_SearchBudget(self.limits, clock, start_time),
		)

		if self.iterative_deepening:
			return self._search_deepening(state, context, start_time, clock)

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

	def _validate_limits(self) -> None:
		"""Reject iterative deepening that nothing would ever stop."""
		limits = self.limits

		if (
			self.iterative_deepening
			and limits.max_depth is None
			and limits.time_limit_seconds is None
			and limits.node_limit is None
			and limits.cancellation_event is None
		):
			raise ValueError(
				"Iterative deepening without a depth limit needs another "
				"limit, otherwise it never stops"
			)

	def _search_deepening(
		self,
		state: StateT,
		context: _SearchContext,
		start_time: float,
		clock: Callable[[], float],
	) -> SearchResult[MoveT]:
		"""Search to depth 1, 2, 3, and so on, and keep the last result."""
		max_depth = self.limits.max_depth

		last_completed: _Node | None = None
		completed_depth: int | None = None
		iterations = 0
		depth = 1

		try:
			while True:
				context.begin_iteration(
					last_completed.best_move
					if last_completed is not None
					else None
				)

				last_completed = self._search_root(state, depth, context)
				completed_depth = depth
				iterations += 1

				# A solved root does not depend on the depth any more.
				if last_completed.solved:
					break

				if max_depth is not None and depth >= max_depth:
					break

				depth += 1
		except _SearchInterrupted as interruption:
			return self._interrupted_result(
				state,
				context,
				interruption.reason,
				start_time,
				clock,
				last_completed=last_completed,
				completed_depth=completed_depth,
				iterations_completed=iterations,
			)

		return SearchResult(
			best_move=last_completed.best_move,
			score=last_completed.score,
			statistics=self._statistics(
				context.counters,
				completed_depth,
				start_time,
				clock,
				iterations,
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
		last_completed: _Node | None = None,
		completed_depth: int | None = None,
		iterations_completed: int | None = None,
	) -> SearchResult[MoveT]:
		"""Build the result of a search that a limit stopped early.

		An iterative deepening search that completed an iteration
		returns that iteration's best move and score, unless the
		unfinished iteration has already found a better move than the
		previous best (see _TreeSearch). Otherwise the best root move
		found so far is returned with its score. Without one, the first
		move of the move ordering is returned with no score, so that a
		position with legal moves always gets a move.
		"""
		best_move = context.best_move
		score = context.best_score

		if last_completed is not None:
			preferred = context.preferred_root_move

			# The previous best move was searched first, and something
			# better has been found since.
			found_better = (
				best_move is not None
				and preferred is not None
				and context.first_root_move == preferred
				and best_move != preferred
			)

			if not found_better:
				best_move = last_completed.best_move
				score = last_completed.score
		elif best_move is None:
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
				completed_depth,
				start_time,
				clock,
				iterations_completed,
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
		iterations_completed: int | None = None,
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
			iterations_completed=iterations_completed,
			elapsed_time_seconds=clock() - start_time,
			completed_depth=completed_depth,
			max_ply_reached=counters.max_ply,
		)

	def _select_moves(
		self,
		state: StateT,
		moves: Sequence[MoveT],
		player: PlayerT,
	) -> tuple[list[MoveT], bool]:
		"""Order the legal moves and keep the ones that the beam allows.

		Returns the moves to search, in the order they are ranked, and
		whether any legal move was dropped. The moves that are kept
		keep the rank they have in the whole ordering.
		"""
		ordered = self._order_moves(state, moves, player)

		if self.beam_width is None or len(ordered) <= self.beam_width:
			return ordered, False

		return ordered[: self.beam_width], True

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
