from collections.abc import Callable

import pytest

from tic_tac_toe import GameState, Player, TicTacToeGame


SYMBOLS = {
	".": None,
	"X": Player.X,
	"O": Player.O,
}


@pytest.fixture
def game() -> TicTacToeGame:
	return TicTacToeGame()


@pytest.fixture
def make_state() -> Callable[..., GameState]:
	"""Build a state from rows such as "XO.", using "." for empty cells.

	The move count defaults to the number of pieces on the board.
	"""

	def factory(
		*rows: str,
		current_player: Player = Player.X,
		move_count: int | None = None,
	) -> GameState:
		board = [[SYMBOLS[cell] for cell in row] for row in rows]

		if move_count is None:
			move_count = sum(
				cell is not None
				for row in board
				for cell in row
			)

		return GameState(
			board=board,
			current_player=current_player,
			move_count=move_count,
		)

	return factory
