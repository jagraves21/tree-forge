"""Dependency tracking on Connect Four.

Searches that share a dependency-tracking transposition table must give
the same results as searches without one, at every depth of iterative
deepening.
"""

import pytest

from connect_four import (
	ConnectFourCanonicalizer,
	ConnectFourEvaluator,
	ConnectFourGame,
	ConnectFourMoveOrdering,
	Move,
)
from tree_forge import Minimax, SearchLimits
from tree_forge.caching import TranspositionTable


class TestConnectFourIterativeDeepening:
	@staticmethod
	def make(game: ConnectFourGame, depth: int, table, **kwargs) -> Minimax:
		return Minimax(
			game,
			evaluator=ConnectFourEvaluator(),
			limits=SearchLimits(max_depth=depth),
			canonicalizer=ConnectFourCanonicalizer(),
			transposition_table=table,
			**kwargs,
		)

	@pytest.mark.parametrize("columns", [
		pytest.param([], id="initial"),
		pytest.param([3, 3, 4, 2, 3, 5], id="mid-game"),
	])
	def test_each_deeper_search_matches_a_search_without_a_table(
		self,
		columns,
	) -> None:
		game = ConnectFourGame()
		table = TranspositionTable(dependency_tracking=True)
		state = game.initial_state()

		for column in columns:
			game.make_move(state, Move(column))

		for depth in (1, 2, 3, 4):
			cached = self.make(
				game,
				depth,
				table,
				alpha_beta=True,
				move_ordering=ConnectFourMoveOrdering(),
			).search(state)
			reference = Minimax(
				game,
				evaluator=ConnectFourEvaluator(),
				limits=SearchLimits(max_depth=depth),
			).search(state)

			assert cached.score == reference.score

	def test_dependency_statistics_are_measured_only_with_tracking(self) -> None:
		game = ConnectFourGame()

		tracked = self.make(
			game,
			3,
			TranspositionTable(dependency_tracking=True),
		).search(game.initial_state()).statistics
		untracked = self.make(
			game,
			3,
			TranspositionTable(dependency_tracking=False),
		).search(game.initial_state()).statistics

		assert tracked.transposition_table_refreshes is not None
		assert tracked.transposition_table_invalidations == 0
		assert untracked.transposition_table_refreshes is None
		assert untracked.transposition_table_invalidations is None
