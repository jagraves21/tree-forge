from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable
from threading import Event
from typing import Any, TypeVar

from ..caching import TranspositionTable
from ..core import (
	Canonicalizer,
	Evaluator,
	Game,
	MoveOrdering,
	SearchAlgorithm,
	SearchLimits,
)
from .minimax import Minimax
from .negamax import Negamax


StateT = TypeVar("StateT")
MoveT = TypeVar("MoveT")
PlayerT = TypeVar("PlayerT")
UndoT = TypeVar("UndoT")


class SearchConfigurationWarning(UserWarning):
	"""A search was created with a setting that had to be switched on.

	It is issued by create_search() when one setting needs another that
	is off, and that can safely be switched on. Like any warning, it can
	be silenced or turned into an error with the warnings module.
	"""


class _ExactCanonicalizer(Canonicalizer[StateT, MoveT]):
	"""Identify positions by their exact key, without symmetries.

	It wraps another canonicalizer and uses only its position_key() and
	position_hash(). Whatever symmetries that canonicalizer supports in
	canonical_position_key() and canonicalize() are ignored, and the
	inherited defaults identify a position by its exact key with
	identity move transformations.
	"""

	def __init__(self, canonicalizer: Canonicalizer[StateT, MoveT]) -> None:
		self.canonicalizer = canonicalizer

	def position_key(self, state: StateT) -> Hashable:
		return self.canonicalizer.position_key(state)

	def position_hash(self, state: StateT) -> int:
		return self.canonicalizer.position_hash(state)


_DEFAULT_LIMITS = SearchLimits()


def create_search(
	game: Game[StateT, MoveT, PlayerT, UndoT],
	*,
	algorithm: SearchAlgorithm = SearchAlgorithm.NEGAMAX,
	max_depth: int | None = _DEFAULT_LIMITS.max_depth,
	time_limit_seconds: float | None = _DEFAULT_LIMITS.time_limit_seconds,
	node_limit: int | None = _DEFAULT_LIMITS.node_limit,
	cancellation_event: Event | None = _DEFAULT_LIMITS.cancellation_event,
	alpha_beta: bool = False,
	iterative_deepening: bool = False,
	beam_width: int | None = None,
	use_transposition_table: bool = False,
	use_canonicalization: bool = False,
	dependency_tracking: bool = False,
	evaluator: Evaluator[StateT, PlayerT] | None = None,
	canonicalizer: Canonicalizer[StateT, MoveT] | None = None,
	move_ordering: MoveOrdering[StateT, MoveT, PlayerT] | None = None,
	transposition_table: TranspositionTable[MoveT] | None = None,
	clock: Callable[[], float] | None = None,
) -> Minimax[StateT, MoveT, PlayerT, UndoT] | Negamax[StateT, MoveT, PlayerT, UndoT]:
	"""Create a search from individual settings.

	Every setting is off unless it is asked for, and nothing is changed
	on the caller's behalf, except in the one case below, which is
	announced with a warning.

	algorithm chooses the class: MINIMAX creates a Minimax and NEGAMAX a
	Negamax. max_depth, time_limit_seconds, node_limit and
	cancellation_event are the limits of the search, as described in
	SearchLimits, and have the same defaults. alpha_beta and
	iterative_deepening are passed on as they are. With a beam_width, a
	position only searches that many moves, which makes the search
	faster and its scores inexact. Iterative deepening without a depth
	limit needs another limit, as for the search classes.

	The settings of the transposition table depend on each other.
	use_transposition_table caches positions in a table. The table needs
	a canonicalizer, which identifies the positions.
	use_canonicalization makes the table treat positions that are
	equivalent under the game's symmetries as one; without it, positions
	are identified by their exact key, even if the canonicalizer supports
	symmetries. dependency_tracking makes the table track dependencies
	between positions.

	Settings that cannot go together raise a ValueError:

	- A beam search cannot use a table, because its scores are not exact.
	  Any setting that calls for a table is therefore an error with it,
	  and so is a canonicalizer, which only serves the table.
	- A table needs a canonicalizer.
	- A canonicalizer with nothing that uses a table is an error:
	  use_transposition_table is off, and no other setting calls for a
	  table.
	- dependency_tracking cannot be asked for with a transposition_table
	  that does not track dependencies.

	If use_canonicalization, dependency_tracking or a transposition_table
	call for a table but use_transposition_table is off, the table is
	switched on, and a SearchConfigurationWarning names the settings that
	required it. To avoid the warning, set use_transposition_table.

	A new table is created for the search, unless a transposition_table
	is passed. A table that is passed keeps its own settings, so it can
	be shared by several searches. dependency_tracking only decides
	whether a table that is created tracks dependencies.
	"""
	if algorithm not in (SearchAlgorithm.MINIMAX, SearchAlgorithm.NEGAMAX):
		raise ValueError(f"Unsupported search algorithm: {algorithm!r}")

	limits = SearchLimits(
		max_depth=max_depth,
		time_limit_seconds=time_limit_seconds,
		node_limit=node_limit,
		cancellation_event=cancellation_event,
	)

	# The settings that call for a transposition table, by name. The
	# canonicalizer is not one of them: it only serves a table.
	calling = []

	if use_transposition_table:
		calling.append("use_transposition_table")

	if transposition_table is not None:
		calling.append("transposition_table")

	if use_canonicalization:
		calling.append("use_canonicalization")

	if dependency_tracking:
		calling.append("dependency_tracking")

	if beam_width is not None:
		involved = (
			calling + ["canonicalizer"]
			if canonicalizer is not None
			else calling
		)

		if involved:
			raise ValueError(
				f"Beam search cannot use a transposition table, because its "
				f"scores are not exact, but {_names(involved)} "
				f"{_call(involved)} for one"
			)

	if canonicalizer is not None and not calling:
		raise ValueError(
			"A canonicalizer is only used with a transposition table, but "
			"use_transposition_table is off and nothing else calls for one"
		)

	table: TranspositionTable[MoveT] | None = None
	search_canonicalizer: Canonicalizer[StateT, MoveT] | None = None

	if calling:
		if canonicalizer is None:
			raise ValueError(
				f"A transposition table needs a canonicalizer to identify "
				f"positions, but {_names(calling)} {_call(calling)} for "
				f"one and none was given"
			)

		if (
			transposition_table is not None
			and dependency_tracking
			and not transposition_table.dependency_tracking
		):
			raise ValueError(
				"dependency_tracking is on, but the transposition_table "
				"that was given does not track dependencies"
			)

		if not use_transposition_table:
			warnings.warn(
				f"{_names(calling)} {_call(calling)} for a transposition "
				f"table, but use_transposition_table is off; "
				f"switching it on",
				SearchConfigurationWarning,
				stacklevel=2,
			)

		table = (
			transposition_table
			if transposition_table is not None
			else TranspositionTable(dependency_tracking=dependency_tracking)
		)

		search_canonicalizer = (
			canonicalizer
			if use_canonicalization
			else _ExactCanonicalizer(canonicalizer)
		)

	search_class: type[Any] = (
		Minimax if algorithm is SearchAlgorithm.MINIMAX else Negamax
	)

	return search_class(
		game,
		evaluator=evaluator,
		limits=limits,
		alpha_beta=alpha_beta,
		canonicalizer=search_canonicalizer,
		transposition_table=table,
		move_ordering=move_ordering,
		clock=clock,
		iterative_deepening=iterative_deepening,
		beam_width=beam_width,
	)


def _names(names: list[str]) -> str:
	"""Join setting names for a message."""
	return ", ".join(names)


def _call(names: list[str]) -> str:
	"""Return the verb that goes with the setting names."""
	return "calls" if len(names) == 1 else "call"
