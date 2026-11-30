from __future__ import annotations

from collections.abc import Hashable
from typing import Generic, TypeVar

from ..caching import TranspositionEntry, TranspositionTable
from ._base import _Counters


MoveT = TypeVar("MoveT")


class _TableWriter(Generic[MoveT]):
	"""Stores search results in a transposition table.

	Positions are stored from the perspective of the player to move,
	which is how the table keeps them. The writer counts the stores and
	the entries that the table reports as stale or recomputed. Without
	a table, or for a position without a canonical form, it stores
	nothing.
	"""

	__slots__ = ("table", "counters")

	def __init__(
		self,
		table: TranspositionTable[MoveT] | None,
		counters: _Counters,
	) -> None:
		self.table = table
		self.counters = counters

	def store(
		self,
		position,
		depth: int | None,
		lower: float | None,
		upper: float | None,
		best_move: MoveT | None,
		solved: bool,
	) -> bool:
		"""Store what is known about a position.

		Returns whether the table changed.
		"""
		if self.table is None or position is None:
			return False

		outcome = self.table.store(
			TranspositionEntry(
				key=position.key,
				depth=depth,
				lower=lower,
				upper=upper,
				best_move=(
					position.to_canonical_move(best_move)
					if best_move is not None
					else None
				),
				solved=solved,
			)
		)

		if outcome.stored:
			self.counters.stores += 1

		self._record(outcome)

		return outcome.stored

	def finish_leaf(
		self,
		position,
		depth: int | None,
		score: float,
		solved: bool,
	) -> None:
		"""Record a position that is not expanded."""
		stored = self.store(position, depth, score, score, None, solved)

		# The position may have been expanded by an earlier search. Its
		# dependencies only go away if this entry replaced that result;
		# a deeper result that was kept still depends on its children.
		if stored and self.table is not None and position is not None:
			self._record(self.table.replace_dependencies(position.key, {}))

	def replace_dependencies(
		self,
		position,
		continuations: dict[Hashable, int],
	) -> None:
		"""Replace the continuations that a stored position depends on."""
		assert self.table is not None

		self._record(
			self.table.replace_dependencies(position.key, continuations)
		)

	def _record(self, outcome) -> None:
		"""Count the stale and recomputed entries reported by the table."""
		self.counters.invalidations += outcome.invalidated or 0
		self.counters.refreshes += outcome.refreshed or 0
