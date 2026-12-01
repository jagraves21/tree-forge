import argparse
import random
import re
import sys
import warnings
from collections import defaultdict
from statistics import mean, stdev
from time import perf_counter, sleep

from tree_forge import (
	SearchAlgorithm,
	SearchConfigurationWarning,
	create_search,
)

from . import (
	ConnectFourCanonicalizer,
	ConnectFourEvaluator,
	ConnectFourGame,
)

from .move_ordering import (
	ConnectFourMoveOrdering,
	RandomConnectFourMoveOrdering,
	RandomizedConnectFourMoveOrdering,
)

from .game import Player


MOVE_ORDERING_TYPES = {
	"tactical": ConnectFourMoveOrdering,
	"randomized": RandomizedConnectFourMoveOrdering,
	"random": RandomConnectFourMoveOrdering,
}

MOVE_ORDERING_CHOICES = (
	"none",
	"tactical",
	"randomized",
	"random",
)

STATISTIC_FIELDS = (
	"nodes_visited",
	"leaf_nodes",
	"terminal_nodes",
	"cutoffs",
	"transposition_table_hits",
	"transposition_table_stores",
	"transposition_table_invalidations",
	"transposition_table_refreshes",
)

PLAYER_TYPES = ("human", "minimax", "negamax", "random")

# The player types that are computer players searching with an algorithm,
# as the SearchAlgorithm of the same name.
SEARCH_PLAYER_TYPES = ("minimax", "negamax")

# The defaults of the command line arguments.
DEFAULT_PLAYER_TYPE = "human"
DEFAULT_GAMES = 1
DEFAULT_DELAY = 0.5
DEFAULT_QUIET = False
DEFAULT_MAX_DEPTH = 4
DEFAULT_TIME_LIMIT_SECONDS = None
DEFAULT_NODE_LIMIT = None
DEFAULT_ALPHA_BETA = False
DEFAULT_ITERATIVE_DEEPENING = False
DEFAULT_BEAM_WIDTH = None
DEFAULT_USE_TRANSPOSITION_TABLE = False
DEFAULT_USE_CANONICALIZATION = False
DEFAULT_DEPENDENCY_TRACKING = False
DEFAULT_MOVE_ORDERING = "none"
DEFAULT_EVALUATOR = False

# The command line prefix of each player, as in --red-player.
PLAYER_PREFIXES = {
	Player.RED: "red",
	Player.YELLOW: "yellow",
}


class Unset:
	"""The value of a player's setting that was not given."""

	def __repr__(self):
		return "UNSET"


UNSET = Unset()


def depth_or_none(text):
	return None if text.lower() == "none" else int(text)


# The search settings. Each one is a setting of create_search(), under
# the same name, and can be set for both players with its flag, or for
# one player with the flag prefixed by that player, as in
# --red-max-depth. A player's own setting overrides the global one.
SEARCH_OPTIONS = {
	"max_depth": {
		"default": DEFAULT_MAX_DEPTH,
		"flags": ("--max-depth",),
		"type": depth_or_none,
		"help": "The maximum search depth, or none for no depth limit.",
	},
	"time_limit_seconds": {
		"default": DEFAULT_TIME_LIMIT_SECONDS,
		"flags": ("--time-limit-seconds",),
		"type": float,
		"help": "The time a search may take, in seconds.",
	},
	"node_limit": {
		"default": DEFAULT_NODE_LIMIT,
		"flags": ("--node-limit",),
		"type": int,
		"help": "The number of positions a search may visit.",
	},
	"alpha_beta": {
		"default": DEFAULT_ALPHA_BETA,
		"flags": ("--alpha-beta",),
		"action": "store_true",
		"help": "Prune the search with alpha-beta.",
	},
	"iterative_deepening": {
		"default": DEFAULT_ITERATIVE_DEEPENING,
		"flags": ("--iterative-deepening",),
		"action": "store_true",
		"help": "Search to depth 1, 2, 3 and so on.",
	},
	"beam_width": {
		"default": DEFAULT_BEAM_WIDTH,
		"flags": ("--beam-width",),
		"type": int,
		"help": "Search only this many moves in every position.",
	},
	"use_transposition_table": {
		"default": DEFAULT_USE_TRANSPOSITION_TABLE,
		"flags": ("--use-transposition-table",),
		"action": "store_true",
		"help": "Cache positions in a transposition table.",
	},
	"use_canonicalization": {
		"default": DEFAULT_USE_CANONICALIZATION,
		"flags": ("--use-canonicalization",),
		"action": "store_true",
		"help": "Treat symmetric positions as one in the table.",
	},
	"dependency_tracking": {
		"default": DEFAULT_DEPENDENCY_TRACKING,
		"flags": ("--dependency-tracking",),
		"action": "store_true",
		"help": "Track dependencies between positions in the table.",
	},
	"move_ordering": {
		"default": DEFAULT_MOVE_ORDERING,
		"flags": ("--move-ordering",),
		"choices": MOVE_ORDERING_CHOICES,
		"help": "The move-ordering strategy.",
	},
	"evaluator": {
		"default": DEFAULT_EVALUATOR,
		"flags": ("--evaluator",),
		"action": "store_true",
		"help": "Use the Connect Four heuristic evaluator.",
	},
}

# The settings that choose an object of this game. The others are passed
# on to create_search() as they are.
OBJECT_OPTIONS = ("move_ordering", "evaluator")

# The settings that need a transposition table, and so a canonicalizer to
# identify the positions in it.
TABLE_OPTIONS = (
	"use_transposition_table",
	"use_canonicalization",
	"dependency_tracking",
)


class ArgumentParser(argparse.ArgumentParser):
	def error(self, message):
		self.print_usage()
		self.exit(2, f"{self.prog}: error: {message}\n")


def positive_int(text):
	value = int(text)

	if value < 1:
		raise argparse.ArgumentTypeError("must be at least 1")

	return value


def non_negative_float(text):
	value = float(text)

	if value < 0:
		raise argparse.ArgumentTypeError("cannot be negative")

	return value


def add_search_option(parser, name, option, prefix=None):
	"""Add a search setting, for both players or for the player with a prefix."""
	flags = option["flags"]
	arguments = {
		key: value
		for key, value in option.items()
		if key not in ("flags", "help")
	}

	if prefix is None:
		default = option["default"]
		arguments["help"] = (
			f"{option['help']} (default: {default})"
			if default not in (None, False)
			else option["help"]
		)
		parser.add_argument(*flags, dest=name, **arguments)

		return

	arguments["default"] = UNSET
	arguments["help"] = f"{option['help']} For this player only."

	parser.add_argument(
		*(f"--{prefix}-{flag[2:]}" for flag in flags),
		dest=f"{prefix}_{name}",
		**arguments,
	)


def create_parser():
	parser = ArgumentParser(
		description="Play Connect Four against a human or AI opponent."
	)

	for prefix in PLAYER_PREFIXES.values():
		parser.add_argument(
			f"--{prefix}-player",
			choices=PLAYER_TYPES,
			default=DEFAULT_PLAYER_TYPE,
		)

	parser.add_argument("--games", type=positive_int, default=DEFAULT_GAMES)

	parser.add_argument(
		"--delay",
		type=non_negative_float,
		default=DEFAULT_DELAY,
	)

	parser.add_argument(
		"--quiet",
		action="store_true",
		default=DEFAULT_QUIET,
		help="Only print the final board for each game and the match summary.",
	)

	for name, option in SEARCH_OPTIONS.items():
		add_search_option(parser, name, option)

		for prefix in PLAYER_PREFIXES.values():
			add_search_option(parser, name, option, prefix)

	return parser


def parse_arguments():
	parser = create_parser()
	args = vars(parser.parse_args())

	if args["games"] > 1 and "human" in (
		args[f"{prefix}_player"] for prefix in PLAYER_PREFIXES.values()
	):
		parser.error(
			"--games greater than 1 requires both players "
			"to be computer-controlled."
		)

	return args


def resolve_player_options(args, prefix):
	"""Return a player's search settings: its own, else the global ones."""
	options = {}

	for name in SEARCH_OPTIONS:
		value = args[f"{prefix}_{name}"]
		options[name] = args[name] if value is UNSET else value

	return options


def create_ai(game, player_type, options):
	"""Create the search of a player type. create_search() checks the settings."""
	settings = {
		name: value
		for name, value in options.items()
		if name not in OBJECT_OPTIONS
	}

	move_ordering_type = MOVE_ORDERING_TYPES.get(
		options.get("move_ordering", "none")
	)

	# The canonicalizer only serves the table, which create_search()
	# refuses to combine with nothing that needs a table.
	needs_table = any(options.get(name) for name in TABLE_OPTIONS)

	return create_search(
		game,
		algorithm=SearchAlgorithm[player_type.upper()],
		**settings,
		evaluator=ConnectFourEvaluator() if options.get("evaluator") else None,
		canonicalizer=ConnectFourCanonicalizer() if needs_table else None,
		move_ordering=(
			move_ordering_type() if move_ordering_type is not None else None
		),
	)


def as_flags(message):
	"""Name the settings in a message by their command line flags."""
	return re.sub(
		r"\b[a-z]+(?:_[a-z]+)+\b",
		lambda match: (
			"--" + match.group().replace("_", "-")
			if match.group() in SEARCH_OPTIONS
			else match.group()
		),
		message,
	)


def fail(message):
	"""Report a problem with the command line and stop."""
	print(f"error: {message}", file=sys.stderr)

	raise SystemExit(2)


def create_player_search(game, player, player_type, args):
	"""Create the search of a player, and report what create_search() says."""
	options = resolve_player_options(args, PLAYER_PREFIXES[player])

	def show(message, category, filename, lineno, file=None, line=None):
		print(
			f"warning: {player.name}: {as_flags(str(message))}",
			file=sys.stderr,
		)

	with warnings.catch_warnings():
		warnings.simplefilter("always", SearchConfigurationWarning)
		warnings.showwarning = show

		try:
			return create_ai(game, player_type, options)
		except ValueError as error:
			fail(f"{player.name}: {as_flags(str(error))}")


def create_players(game, args):
	players = {}
	ais = {}
	transposition_tables = {}

	for player, prefix in PLAYER_PREFIXES.items():
		players[player] = args[f"{prefix}_player"]

		if players[player] in SEARCH_PLAYER_TYPES:
			ais[player] = create_player_search(
				game,
				player,
				players[player],
				args,
			)
			transposition_tables[player] = ais[player].transposition_table
		else:
			ais[player] = None
			transposition_tables[player] = None

	return players, ais, transposition_tables


def get_human_move(game, state):
	legal_moves = list(game.legal_moves(state))

	if not legal_moves:
		return None

	columns = {move.column: move for move in legal_moves}

	print(
		"\nAvailable columns: "
		+ " ".join(str(column) for column in columns)
	)

	while True:
		choice = input("\nChoose a column: ").strip()

		try:
			column = int(choice)

			if column in columns:
				return columns[column]

		except ValueError:
			pass

		print("Invalid choice. Enter one of the listed columns.")


def print_search_statistics(result):
	print(result)


def update_statistics(totals, player, statistics, duration):
	if statistics is None:
		return

	# Each search contributes one sample per statistic. A statistic
	# that was not measured (None) contributes no sample.
	for field in STATISTIC_FIELDS:
		value = getattr(statistics, field, None)

		if value is not None:
			totals[player][field].append(value)

	totals[player]["search_time"].append(duration)


def summarize(values, precision=1):
	"""Return the min, max and mean +- std of a list of samples."""
	if not values:
		return "n/a"

	spread = stdev(values) if len(values) > 1 else 0.0

	return (
		f"min {min(values):>10,.{precision}f}  "
		f"max {max(values):>10,.{precision}f}  "
		f"mean {mean(values):>10,.{precision}f} "
		f"± {spread:,.{precision}f}"
	)


def print_current_player(game, state, player_names):
	"""Print the player to move, with its piece."""
	player = game.current_player(state)

	print(f"Current Player: {player_names[player]} ({player.name})")


def play_game(
	game,
	players,
	ais,
	player_names=None,
	delay=0.0,
	game_number=1,
	statistics_totals=None,
	quiet=False,
):
	state = game.initial_state()
	turn_number = 1

	if player_names is None:
		player_names = {
			Player.RED: "Red",
			Player.YELLOW: "Yellow",
		}

	if not quiet:
		print(f"\nStarting Game {game_number}:")
		print(f"Turn: {turn_number}")
		print_current_player(game, state, player_names)
		print()
		print(state)
		print()

	while not game.is_terminal(state):
		player = game.current_player(state)
		player_type = players[player]

		search_duration = 0.0
		result = None

		if player_type == "human":
			move = get_human_move(game, state)

		elif player_type == "random":
			legal_moves = game.legal_moves(state)
			move = random.choice(legal_moves) if legal_moves else None

		else:
			search = ais[player]

			search_start = perf_counter()
			result = search.search(state)
			search_duration = perf_counter() - search_start

			move = result.best_move

		if move is None:
			break

		game.make_move(state, move)

		if result is not None:
			if not quiet:
				print_search_statistics(result)

			if statistics_totals is not None:
				update_statistics(
					statistics_totals,
					player,
					result.statistics,
					search_duration,
				)

		if not quiet:
			print()
			print("Current Game:")

			turn_number += 1

			if not game.is_terminal(state):
				print(f"Turn: {turn_number}")
				print_current_player(game, state, player_names)
			else:
				print("Game Over")

			print()
			print(state)
			print()

		remaining_delay = delay - search_duration

		if remaining_delay > 0:
			sleep(remaining_delay)

	winner = game.winner(state)

	if winner is None:
		print("Game ended in a draw!")
	else:
		print(f"{player_names[winner]} ({winner.name}) wins!")

	return winner


def print_aggregate_statistics(
	results,
	statistics_totals,
	transposition_tables,
):
	total_games = sum(results.values())

	print("\n" + "=" * 50)
	print("MATCH RESULTS")
	print("=" * 50)

	print(f"{'Games played:':<32} {total_games}")
	print(f"{'Red wins:':<32} {results[Player.RED]}")
	print(f"{'Yellow wins:':<32} {results[Player.YELLOW]}")
	print(f"{'Draws:':<32} {results[None]}")

	print("\nSEARCH STATISTICS (per search: min, max, mean ± std)")

	for player in (Player.RED, Player.YELLOW):
		totals = statistics_totals[player]
		search_times = totals["search_time"]

		print(f"\n{player.name}:")

		if not search_times:
			print("  No searches performed.")
			continue

		print(f"  Searches: {len(search_times)}")
		print(f"  Total search time: {sum(search_times):.6f}s")
		print(f"  {'Search time (s)':<36} {summarize(search_times, 6)}")

		for field in STATISTIC_FIELDS:
			label = field.replace("_", " ").title()
			print(f"  {label:<36} {summarize(totals[field])}")

	print("\nTRANSPOSITION TABLE SIZES")

	for player in (Player.RED, Player.YELLOW):
		table = transposition_tables[player]
		size = len(table) if table is not None else 0

		print(f"  {player.name}: {size:,}")

	print("\n" + "=" * 50)


def main(
	red_player=DEFAULT_PLAYER_TYPE,
	yellow_player=DEFAULT_PLAYER_TYPE,
	games=DEFAULT_GAMES,
	delay=DEFAULT_DELAY,
	quiet=DEFAULT_QUIET,
	max_depth=DEFAULT_MAX_DEPTH,
	red_max_depth=UNSET,
	yellow_max_depth=UNSET,
	time_limit_seconds=DEFAULT_TIME_LIMIT_SECONDS,
	red_time_limit_seconds=UNSET,
	yellow_time_limit_seconds=UNSET,
	node_limit=DEFAULT_NODE_LIMIT,
	red_node_limit=UNSET,
	yellow_node_limit=UNSET,
	alpha_beta=DEFAULT_ALPHA_BETA,
	red_alpha_beta=UNSET,
	yellow_alpha_beta=UNSET,
	iterative_deepening=DEFAULT_ITERATIVE_DEEPENING,
	red_iterative_deepening=UNSET,
	yellow_iterative_deepening=UNSET,
	beam_width=DEFAULT_BEAM_WIDTH,
	red_beam_width=UNSET,
	yellow_beam_width=UNSET,
	use_transposition_table=DEFAULT_USE_TRANSPOSITION_TABLE,
	red_use_transposition_table=UNSET,
	yellow_use_transposition_table=UNSET,
	use_canonicalization=DEFAULT_USE_CANONICALIZATION,
	red_use_canonicalization=UNSET,
	yellow_use_canonicalization=UNSET,
	dependency_tracking=DEFAULT_DEPENDENCY_TRACKING,
	red_dependency_tracking=UNSET,
	yellow_dependency_tracking=UNSET,
	move_ordering=DEFAULT_MOVE_ORDERING,
	red_move_ordering=UNSET,
	yellow_move_ordering=UNSET,
	evaluator=DEFAULT_EVALUATOR,
	red_evaluator=UNSET,
	yellow_evaluator=UNSET,
):
	# Every parameter is a command line argument, under the same name.
	args = dict(locals())

	game = ConnectFourGame()

	# Create the AI instances and transposition tables only once.
	# Reuse them across all games.
	players, ais, transposition_tables = create_players(game, args)

	player_names = {
		player: f"{player.name.title()} ({player_type})"
		for player, player_type in players.items()
	}

	results = defaultdict(int)

	# Each player's statistics are collected as one list of samples
	# per statistic, with one sample per search.
	statistics_totals = {
		player: defaultdict(list) for player in PLAYER_PREFIXES
	}

	for game_number in range(1, games + 1):
		winner = play_game(
			game,
			players,
			ais,
			player_names=player_names,
			delay=delay,
			game_number=game_number,
			statistics_totals=statistics_totals,
			quiet=quiet,
		)

		results[winner] += 1

	# Print aggregate results after all games.
	if games > 1:
		print_aggregate_statistics(
			results,
			statistics_totals,
			transposition_tables,
		)


if __name__ == "__main__":
	main(**parse_arguments())
