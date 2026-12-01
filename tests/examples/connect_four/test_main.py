import ast
import inspect
import re
import sys
import textwrap
from unittest.mock import patch

import pytest

from tree_forge import (
	Evaluator,
	Minimax,
	Negamax,
	SearchAlgorithm,
	SearchConfigurationWarning,
	create_search,
)

from connect_four import (
	ConnectFourCanonicalizer,
	ConnectFourEvaluator,
	ConnectFourGame,
	ConnectFourMoveOrdering,
	Player,
	RandomConnectFourMoveOrdering,
	RandomizedConnectFourMoveOrdering,
)
from connect_four import main as main_module


ORDERINGS = {
	"tactical": ConnectFourMoveOrdering,
	"randomized": RandomizedConnectFourMoveOrdering,
	"random": RandomConnectFourMoveOrdering,
}

FIRST, SECOND = Player.RED, Player.YELLOW
FIRST_PREFIX, SECOND_PREFIX = "red", "yellow"

# The create_search() parameters that are not command line settings:
# objects that the script supplies itself, or that nothing on a command
# line can describe. The algorithm is the type of the player.
NOT_ON_THE_COMMAND_LINE = {
	"algorithm",
	"canonicalizer",
	"transposition_table",
	"clock",
	"cancellation_event",
}


def parse(*arguments):
	"""Parse command line arguments, as the script does."""
	with patch.object(sys, "argv", ["main", *arguments]):
		return main_module.parse_arguments()


def run(*arguments):
	"""Run the script with these command line arguments."""
	main_module.main(**parse(*arguments))


def run_main(*arguments):
	"""Play one fast game between two computer players, without a delay."""
	run(
		f"--{FIRST_PREFIX}-player",
		"minimax",
		f"--{SECOND_PREFIX}-player",
		"minimax",
		"--max-depth",
		"2",
		"--delay",
		"0",
		"--quiet",
		*arguments,
	)


def fail_with(capsys, *arguments):
	"""Run main() with arguments that have to fail, and return the error."""
	with pytest.raises(SystemExit) as error:
		run_main(*arguments)

	assert error.value.code == 2

	return capsys.readouterr()


def given(**settings):
	"""The settings of a player, as resolve_player_options() returns them."""
	return settings


class TestEverySettingIsOnTheCommandLine:
	def test_every_option_of_create_search_is_covered(self) -> None:
		parameters = set(inspect.signature(create_search).parameters)
		parameters.discard("game")

		assert parameters == (
			set(main_module.SEARCH_OPTIONS) | NOT_ON_THE_COMMAND_LINE
		)

	@pytest.mark.parametrize("name", sorted(main_module.SEARCH_OPTIONS))
	def test_every_setting_has_a_global_and_a_player_flag(
		self,
		name: str,
	) -> None:
		args = parse()

		assert name in args
		assert f"{FIRST_PREFIX}_{name}" in args
		assert f"{SECOND_PREFIX}_{name}" in args

	@pytest.mark.parametrize(
		("flag", "text", "name", "expected"),
		[
			("--max-depth", "3", "max_depth", 3),
			("--max-depth", "none", "max_depth", None),
			("--time-limit-seconds", "1.5", "time_limit_seconds", 1.5),
			("--node-limit", "500", "node_limit", 500),
			("--beam-width", "2", "beam_width", 2),
			("--move-ordering", "random", "move_ordering", "random"),
		],
	)
	def test_settings_with_a_value(
		self,
		flag: str,
		text: str,
		name: str,
		expected,
	) -> None:
		assert parse(flag, text)[name] == expected
		assert parse(f"--{FIRST_PREFIX}-{flag[2:]}", text)[
			f"{FIRST_PREFIX}_{name}"
		] == expected
		assert parse(f"--{SECOND_PREFIX}-{flag[2:]}", text)[
			f"{SECOND_PREFIX}_{name}"
		] == expected

	@pytest.mark.parametrize(
		("flag", "name"),
		[
			("--alpha-beta", "alpha_beta"),
			("--iterative-deepening", "iterative_deepening"),
			("--use-transposition-table", "use_transposition_table"),
			("--use-canonicalization", "use_canonicalization"),
			("--dependency-tracking", "dependency_tracking"),
			("--evaluator", "evaluator"),
		],
	)
	def test_switches(self, flag: str, name: str) -> None:
		first = f"--{FIRST_PREFIX}-{flag[2:]}"

		assert parse()[name] is False
		assert parse(flag)[name] is True
		assert parse(first)[f"{FIRST_PREFIX}_{name}"] is True
		assert parse(first)[name] is False

	@pytest.mark.parametrize(
		"name",
		[
			name
			for name, option in main_module.SEARCH_OPTIONS.items()
			if option.get("action") == "store_true"
		],
	)
	def test_a_switch_that_is_off_by_default_is_only_turned_on(
		self,
		name: str,
	) -> None:
		assert getattr(main_module, f"DEFAULT_{name.upper()}") is False

	@pytest.mark.parametrize(
		"flag",
		[
			"--no-alpha-beta",
			"--no-iterative-deepening",
			"--no-use-transposition-table",
			"--no-use-canonicalization",
			"--no-dependency-tracking",
			"--no-evaluator",
			f"--no-{FIRST_PREFIX}-alpha-beta",
			f"--no-{SECOND_PREFIX}-evaluator",
			"--no-quiet",
		],
	)
	def test_there_are_no_no_flags(self, flag: str, capsys) -> None:
		with pytest.raises(SystemExit) as error:
			parse(flag)

		assert error.value.code == 2
		assert "unrecognized arguments" in capsys.readouterr().err

	@pytest.mark.parametrize(
		"flag",
		[
			"--algorithm",
			f"--{FIRST_PREFIX}-algorithm",
			f"--{SECOND_PREFIX}-algorithm",
		],
	)
	def test_the_algorithm_is_the_player_type(self, flag: str, capsys) -> None:
		with pytest.raises(SystemExit) as error:
			parse(flag, "negamax")

		assert error.value.code == 2
		assert "unrecognized arguments" in capsys.readouterr().err

	def test_the_player_types(self) -> None:
		assert main_module.PLAYER_TYPES == (
			"human",
			"minimax",
			"negamax",
			"random",
		)

	@pytest.mark.parametrize("player_type", main_module.PLAYER_TYPES)
	def test_a_player_can_be_of_every_type(self, player_type: str) -> None:
		args = parse(
			f"--{FIRST_PREFIX}-player",
			player_type,
			f"--{SECOND_PREFIX}-player",
			player_type,
		)

		assert args[f"{FIRST_PREFIX}_player"] == player_type
		assert args[f"{SECOND_PREFIX}_player"] == player_type

	@pytest.mark.parametrize(
		"flag",
		[
			"--depth",
			"--transposition-table",
			"--canonicalization",
			f"--{FIRST_PREFIX}-depth",
			f"--{FIRST_PREFIX}-transposition-table",
		],
	)
	def test_the_old_flags_are_gone(self, flag: str, capsys) -> None:
		arguments = [flag, "3"] if flag.endswith("depth") else [flag]

		with pytest.raises(SystemExit) as error:
			parse(*arguments)

		assert error.value.code == 2
		assert "unrecognized arguments" in capsys.readouterr().err


class TestParseArguments:
	def test_the_players_are_human_by_default(self) -> None:
		args = parse()

		assert args[f"{FIRST_PREFIX}_player"] == "human"
		assert args[f"{SECOND_PREFIX}_player"] == "human"

	def test_the_other_defaults(self) -> None:
		args = parse()

		assert args["games"] == main_module.DEFAULT_GAMES
		assert args["delay"] == main_module.DEFAULT_DELAY
		assert args["quiet"] is main_module.DEFAULT_QUIET

	@pytest.mark.parametrize("name", sorted(main_module.SEARCH_OPTIONS))
	def test_the_defaults_are_the_constants_of_the_script(
		self,
		name: str,
	) -> None:
		constant = getattr(main_module, f"DEFAULT_{name.upper()}")

		assert parse()[name] == constant
		assert main_module.SEARCH_OPTIONS[name]["default"] == constant

	def test_the_defaults(self) -> None:
		assert main_module.DEFAULT_PLAYER_TYPE == "human"
		assert main_module.DEFAULT_MAX_DEPTH == 4
		assert main_module.DEFAULT_MOVE_ORDERING == "none"

	def test_no_default_is_written_into_the_help_of_a_switch(
		self,
		capsys,
	) -> None:
		with pytest.raises(SystemExit):
			parse("--help")

		assert "(default: False)" not in capsys.readouterr().out

	@pytest.mark.parametrize("name", sorted(main_module.SEARCH_OPTIONS))
	def test_a_player_setting_is_not_given_by_default(self, name: str) -> None:
		args = parse()

		assert args[f"{FIRST_PREFIX}_{name}"] is main_module.UNSET
		assert args[f"{SECOND_PREFIX}_{name}"] is main_module.UNSET

	@pytest.mark.parametrize("name", [*ORDERINGS, "none"])
	def test_accepts_every_move_ordering(self, name: str) -> None:
		assert parse("--move-ordering", name)["move_ordering"] == name

	@pytest.mark.parametrize(
		"arguments",
		[
			("--move-ordering", "bogus"),
			("--max-depth", "deep"),
			("--node-limit", "many"),
			("--time-limit-seconds", "soon"),
			("--beam-width", "wide"),
			(f"--{FIRST_PREFIX}-player", "bogus"),
		],
	)
	def test_rejects_values_that_cannot_be_read(
		self,
		arguments: tuple,
		capsys,
	) -> None:
		with pytest.raises(SystemExit) as error:
			parse(*arguments)

		assert error.value.code == 2
		assert "error:" in capsys.readouterr().err

	@pytest.mark.parametrize(
		("arguments", "message"),
		[
			(("--games", "0"), "must be at least 1"),
			(("--delay", "-1"), "cannot be negative"),
			(
				(f"--{FIRST_PREFIX}-player", "human", "--games", "2"),
				"computer-controlled",
			),
		],
	)
	def test_rejects_the_options_of_the_script_itself(
		self,
		arguments: tuple,
		message: str,
		capsys,
	) -> None:
		with pytest.raises(SystemExit) as error:
			parse(*arguments)

		assert error.value.code == 2
		assert message in capsys.readouterr().err

	def test_several_games_are_allowed_for_computer_players(self) -> None:
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"minimax",
			f"--{SECOND_PREFIX}-player",
			"random",
			"--games",
			"5",
		)

		assert args["games"] == 5

	def test_settings_are_not_checked_against_each_other(self) -> None:
		# Whether they fit together is for create_search() to say.
		args = parse(
			"--beam-width",
			"3",
			"--use-transposition-table",
			"--dependency-tracking",
		)

		assert args["beam_width"] == 3
		assert args["use_transposition_table"] is True


class TestResolvePlayerOptions:
	def test_the_global_settings_apply_when_the_player_sets_nothing(
		self,
	) -> None:
		args = parse("--max-depth", "3", "--alpha-beta")

		options = main_module.resolve_player_options(args, FIRST_PREFIX)

		assert options["max_depth"] == 3
		assert options["alpha_beta"] is True

	def test_the_players_settings_override_the_global_ones(self) -> None:
		args = parse(
			"--max-depth",
			"3",
			f"--{FIRST_PREFIX}-max-depth",
			"5",
			f"--{FIRST_PREFIX}-alpha-beta",
		)

		first = main_module.resolve_player_options(args, FIRST_PREFIX)
		second = main_module.resolve_player_options(args, SECOND_PREFIX)

		assert first["max_depth"] == 5
		assert first["alpha_beta"] is True
		assert second["max_depth"] == 3
		assert second["alpha_beta"] is False

	def test_a_player_can_have_no_depth_limit(self) -> None:
		args = parse(f"--{FIRST_PREFIX}-max-depth", "none")

		options = main_module.resolve_player_options(args, FIRST_PREFIX)

		assert options["max_depth"] is None

	def test_every_setting_is_resolved(self) -> None:
		options = main_module.resolve_player_options(parse(), FIRST_PREFIX)

		assert set(options) == set(main_module.SEARCH_OPTIONS)

	def test_the_defaults_of_the_script_apply(self) -> None:
		options = main_module.resolve_player_options(parse(), FIRST_PREFIX)

		assert options["max_depth"] == main_module.DEFAULT_MAX_DEPTH
		assert options["beam_width"] is main_module.DEFAULT_BEAM_WIDTH
		assert options["alpha_beta"] is main_module.DEFAULT_ALPHA_BETA
		assert options["node_limit"] is main_module.DEFAULT_NODE_LIMIT

	def test_each_setting_is_resolved_independently(self) -> None:
		args = parse(
			f"--{FIRST_PREFIX}-beam-width",
			"2",
			"--node-limit",
			"100",
		)

		first = main_module.resolve_player_options(args, FIRST_PREFIX)
		second = main_module.resolve_player_options(args, SECOND_PREFIX)

		assert first["beam_width"] == 2
		assert first["node_limit"] == 100
		assert second["beam_width"] is None
		assert second["node_limit"] == 100


class TestCreateAi:
	def test_without_settings_it_uses_the_defaults_of_the_search(
		self,
		game: ConnectFourGame,
	) -> None:
		search = main_module.create_ai(game, "negamax", given())

		assert type(search) is Negamax
		assert search.alpha_beta is False
		assert search.iterative_deepening is False
		assert search.beam_width is None
		assert search.move_ordering is None
		assert search.transposition_table is None
		assert search.canonicalizer is None
		assert type(search.evaluator) is Evaluator

	@pytest.mark.parametrize(
		("player_type", "cls"),
		[("minimax", Minimax), ("negamax", Negamax)],
	)
	def test_the_algorithm_is_the_player_type(
		self,
		game: ConnectFourGame,
		player_type: str,
		cls,
	) -> None:
		search = main_module.create_ai(game, player_type, given())

		assert type(search) is cls

	def test_a_player_type_that_does_not_search_has_no_algorithm(
		self,
		game: ConnectFourGame,
	) -> None:
		with pytest.raises(KeyError):
			main_module.create_ai(game, "random", given())

	def test_the_limits(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(max_depth=3, time_limit_seconds=1.5, node_limit=200),
		)

		assert search.limits.max_depth == 3
		assert search.limits.time_limit_seconds == 1.5
		assert search.limits.node_limit == 200

	def test_no_depth_limit(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(max_depth=None, node_limit=100, iterative_deepening=True),
		)

		assert search.limits.max_depth is None

	def test_alpha_beta_deepening_and_beam(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(alpha_beta=True, iterative_deepening=True, beam_width=3),
		)

		assert search.alpha_beta is True
		assert search.iterative_deepening is True
		assert search.beam_width == 3

	def test_the_game_evaluator(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(game, "negamax", given(evaluator=True))

		assert isinstance(search.evaluator, ConnectFourEvaluator)

	def test_without_the_evaluator_the_default_is_used(
		self,
		game: ConnectFourGame,
	) -> None:
		search = main_module.create_ai(game, "negamax", given(evaluator=False))

		assert type(search.evaluator) is Evaluator

	@pytest.mark.parametrize("name", sorted(ORDERINGS))
	def test_the_move_ordering(self, game: ConnectFourGame, name: str) -> None:
		search = main_module.create_ai(game, "negamax", given(move_ordering=name))

		assert isinstance(search.move_ordering, ORDERINGS[name])

	def test_no_move_ordering(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(game, "negamax", given(move_ordering="none"))

		assert search.move_ordering is None

	def test_the_move_ordering_choices_match_the_available_orderings(
		self,
	) -> None:
		assert set(main_module.MOVE_ORDERING_CHOICES) == {"none", *ORDERINGS}

	def test_a_table_gets_a_canonicalizer(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(use_transposition_table=True),
		)

		assert search.transposition_table is not None
		assert search.canonicalizer is not None
		assert not isinstance(search.canonicalizer, ConnectFourCanonicalizer)

	def test_canonicalization_uses_the_symmetries_of_the_game(
		self,
		game: ConnectFourGame,
	) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(use_transposition_table=True, use_canonicalization=True),
		)

		assert isinstance(search.canonicalizer, ConnectFourCanonicalizer)

	def test_dependency_tracking_is_on_the_table(self, game: ConnectFourGame) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(use_transposition_table=True, dependency_tracking=True),
		)

		assert search.transposition_table.dependency_tracking is True

	def test_without_dependency_tracking_the_table_does_not_track(
		self,
		game: ConnectFourGame,
	) -> None:
		search = main_module.create_ai(
			game,
			"negamax",
			given(use_transposition_table=True),
		)

		assert search.transposition_table.dependency_tracking is False

	def test_no_canonicalizer_is_passed_without_a_table_setting(
		self,
		game: ConnectFourGame,
	) -> None:
		# create_search() rejects a canonicalizer that nothing uses.
		search = main_module.create_ai(
			game,
			"negamax",
			given(use_transposition_table=False, use_canonicalization=False),
		)

		assert search.canonicalizer is None

	def test_the_settings_are_not_checked_by_the_script(
		self,
		game: ConnectFourGame,
	) -> None:
		with pytest.raises(ValueError, match="Beam search"):
			main_module.create_ai(
				game,
				"negamax",
				given(beam_width=3, use_transposition_table=True),
			)

	def test_it_passes_the_settings_on_to_create_search(
		self,
		game: ConnectFourGame,
		monkeypatch,
	) -> None:
		received = {}

		def recorder(game, **settings):
			received.update(settings)

			return "search"

		monkeypatch.setattr(main_module, "create_search", recorder)

		result = main_module.create_ai(
			game,
			"negamax",
			given(max_depth=3, beam_width=2, dependency_tracking=True),
		)

		assert result == "search"
		assert received["algorithm"] is SearchAlgorithm.NEGAMAX
		assert received["max_depth"] == 3
		assert received["beam_width"] == 2
		assert received["dependency_tracking"] is True
		assert "node_limit" not in received
		assert "alpha_beta" not in received


class TestAsFlags:
	def test_settings_are_named_by_their_flags(self) -> None:
		message = "use_transposition_table calls for one; max_depth is wrong"

		assert main_module.as_flags(message) == (
			"--use-transposition-table calls for one; --max-depth is wrong"
		)

	def test_other_words_are_left_alone(self) -> None:
		message = "A transposition_table needs a canonicalizer to evaluate"

		assert main_module.as_flags(message) == message

	@pytest.mark.parametrize("name", sorted(main_module.SEARCH_OPTIONS))
	def test_every_setting_is_known(self, name: str) -> None:
		if "_" in name:
			assert main_module.as_flags(name) == "--" + name.replace("_", "-")


class TestCreatePlayers:
	def test_only_the_searching_players_get_a_search(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"minimax",
			f"--{SECOND_PREFIX}-player",
			"random",
		)

		players, ais, tables = main_module.create_players(game, args)

		assert players == {FIRST: "minimax", SECOND: "random"}
		assert type(ais[FIRST]) is Minimax
		assert ais[SECOND] is None
		assert tables == {FIRST: None, SECOND: None}

	def test_each_minimax_player_gets_its_own_search_and_table(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"minimax",
			f"--{SECOND_PREFIX}-player",
			"minimax",
			"--use-transposition-table",
		)

		_, ais, tables = main_module.create_players(game, args)

		assert ais[FIRST] is not ais[SECOND]
		assert tables[FIRST] is not tables[SECOND]
		assert tables[FIRST] is not None

	def test_the_player_type_is_the_algorithm(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"negamax",
			f"--{SECOND_PREFIX}-player",
			"minimax",
		)

		players, ais, _ = main_module.create_players(game, args)

		assert players == {FIRST: "negamax", SECOND: "minimax"}
		assert type(ais[FIRST]) is Negamax
		assert type(ais[SECOND]) is Minimax

	def test_two_players_can_use_the_same_algorithm(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"negamax",
			f"--{SECOND_PREFIX}-player",
			"negamax",
		)

		_, ais, _ = main_module.create_players(game, args)

		assert type(ais[FIRST]) is Negamax
		assert type(ais[SECOND]) is Negamax

	def test_human_and_random_players_get_no_search(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"human",
			f"--{SECOND_PREFIX}-player",
			"random",
		)

		_, ais, tables = main_module.create_players(game, args)

		assert ais == {FIRST: None, SECOND: None}
		assert tables == {FIRST: None, SECOND: None}

	def test_the_settings_of_players_that_do_not_search_are_not_used(
		self,
	) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"random",
			f"--{FIRST_PREFIX}-beam-width",
			"3",
			f"--{FIRST_PREFIX}-use-transposition-table",
		)

		players, ais, _ = main_module.create_players(game, args)

		assert players[FIRST] == "random"
		assert ais[FIRST] is None


class TestProblemsAreReportedNicely:
	def test_a_conflict_is_reported_and_stops_the_program(
		self,
		capsys,
	) -> None:
		captured = fail_with(
			capsys,
			"--beam-width",
			"3",
			"--use-transposition-table",
		)

		assert captured.err.startswith("error: ")
		assert "Beam search cannot use a transposition table" in captured.err
		assert captured.out == ""

	def test_the_error_names_the_player_and_the_flags(self, capsys) -> None:
		captured = fail_with(
			capsys,
			f"--{SECOND_PREFIX}-beam-width",
			"3",
			f"--{SECOND_PREFIX}-use-transposition-table",
		)

		assert f"error: {SECOND.name}:" in captured.err
		assert "--use-transposition-table" in captured.err
		assert "use_transposition_table" not in captured.err

	def test_it_is_a_message_and_not_a_traceback(self, capsys) -> None:
		captured = fail_with(
			capsys,
			"--beam-width",
			"3",
			"--dependency-tracking",
		)

		assert "Traceback" not in captured.err
		assert len(captured.err.strip().splitlines()) == 1

	def test_a_value_the_search_rejects_is_reported(self, capsys) -> None:
		captured = fail_with(capsys, "--max-depth", "0")

		assert "error: " in captured.err
		assert "--max-depth" in captured.err

	def test_iterative_deepening_without_any_limit_is_reported(
		self,
		capsys,
	) -> None:
		captured = fail_with(
			capsys,
			"--max-depth",
			"none",
			"--iterative-deepening",
		)

		assert "Iterative deepening" in captured.err

	def test_a_table_setting_that_calls_for_a_table_warns(
		self,
		capsys,
	) -> None:
		run_main("--dependency-tracking")

		captured = capsys.readouterr()

		assert f"warning: {FIRST.name}:" in captured.err
		assert f"warning: {SECOND.name}:" in captured.err
		assert "--dependency-tracking" in captured.err
		assert "--use-transposition-table" in captured.err

	def test_the_game_is_played_after_a_warning(self, capsys) -> None:
		run_main("--use-canonicalization")

		captured = capsys.readouterr()

		assert "warning:" in captured.err
		assert captured.out.strip().endswith(("wins!", "draw!"))

	def test_there_is_no_warning_when_the_table_is_asked_for(
		self,
		capsys,
	) -> None:
		run_main("--use-transposition-table", "--use-canonicalization")

		assert capsys.readouterr().err == ""

	def test_the_player_is_named_in_a_warning_for_one_player(
		self,
		capsys,
	) -> None:
		run_main(f"--{FIRST_PREFIX}-dependency-tracking")

		err = capsys.readouterr().err

		assert f"warning: {FIRST.name}:" in err
		assert f"warning: {SECOND.name}:" not in err

	def test_the_settings_of_a_player_who_does_not_search_are_not_reported(
		self,
		capsys,
	) -> None:
		run(
			f"--{FIRST_PREFIX}-player",
			"random",
			f"--{SECOND_PREFIX}-player",
			"minimax",
			"--max-depth",
			"2",
			"--delay",
			"0",
			"--quiet",
			f"--{FIRST_PREFIX}-beam-width",
			"3",
			f"--{FIRST_PREFIX}-use-transposition-table",
		)

		assert capsys.readouterr().err == ""

	def test_the_script_leaves_the_checking_to_create_search(
		self,
		capsys,
		monkeypatch,
	) -> None:
		calls = []

		def create_search_that_refuses(game, **settings):
			calls.append(settings)

			raise ValueError("the beam_width is too wide")

		monkeypatch.setattr(
			main_module,
			"create_search",
			create_search_that_refuses,
		)

		captured = fail_with(capsys, "--beam-width", "3")

		assert len(calls) == 1
		assert (
			f"error: {FIRST.name}: the --beam-width is too wide"
			in captured.err
		)

	def test_a_warning_from_create_search_is_shown(
		self,
		capsys,
		monkeypatch,
	) -> None:
		import warnings

		def create_search_that_warns(game, **settings):
			warnings.warn("be careful", SearchConfigurationWarning)

			return create_search(game, **settings)

		monkeypatch.setattr(
			main_module,
			"create_search",
			create_search_that_warns,
		)

		run_main()

		err = capsys.readouterr().err

		assert f"warning: {FIRST.name}: be careful" in err
		assert f"warning: {SECOND.name}: be careful" in err


class TestMain:
	def test_it_takes_a_parameter_for_every_argument(self) -> None:
		parameters = set(inspect.signature(main_module.main).parameters)

		assert parameters == set(parse())

	def test_the_defaults_of_main_are_those_of_the_arguments(self) -> None:
		args = parse()
		parameters = inspect.signature(main_module.main).parameters

		for name, parameter in parameters.items():
			assert parameter.default == args[name], name

	def test_the_defaults_of_main_are_named_constants(self) -> None:
		source = textwrap.dedent(inspect.getsource(main_module.main))
		arguments = ast.parse(source).body[0].args
		defaults = [*arguments.defaults, *arguments.kw_defaults]

		assert defaults
		assert all(isinstance(default, ast.Name) for default in defaults)

		for default in defaults:
			assert default.id == "UNSET" or default.id.startswith("DEFAULT_")

	def test_the_defaults_of_main_are_the_constants(self) -> None:
		parameters = inspect.signature(main_module.main).parameters

		for name, parameter in parameters.items():
			if parameter.default is main_module.UNSET:
				continue

			constant = name.upper()

			if name.endswith("_player"):
				constant = "PLAYER_TYPE"

			assert parameter.default == getattr(
				main_module,
				f"DEFAULT_{constant}",
			), name

	def test_it_does_not_take_the_command_line(self) -> None:
		assert "argv" not in inspect.signature(main_module.main).parameters

	def test_it_plays_with_the_values_it_is_given(self, capsys) -> None:
		main_module.main(
			**{
				f"{FIRST_PREFIX}_player": "minimax",
				f"{SECOND_PREFIX}_player": "minimax",
				"max_depth": 2,
				"delay": 0,
				"quiet": True,
			}
		)

		assert capsys.readouterr().out.strip().endswith(("wins!", "draw!"))

	def test_player_settings_are_given_by_the_players_name(
		self,
		capsys,
	) -> None:
		main_module.main(
			**{
				f"{FIRST_PREFIX}_player": "minimax",
				f"{SECOND_PREFIX}_player": "negamax",
				"max_depth": 2,
				f"{FIRST_PREFIX}_beam_width": 3,
				"delay": 0,
				"quiet": True,
			}
		)

		assert capsys.readouterr().err == ""

	def test_a_conflict_in_the_values_is_reported(self, capsys) -> None:
		with pytest.raises(SystemExit) as error:
			main_module.main(
				**{
					f"{FIRST_PREFIX}_player": "minimax",
					"beam_width": 3,
					"use_transposition_table": True,
					"delay": 0,
				}
			)

		assert error.value.code == 2
		assert "error: " in capsys.readouterr().err

	def test_an_unknown_setting_is_a_type_error(self) -> None:
		with pytest.raises(TypeError):
			main_module.main(depth=3)


class TestPlayGame:
	@pytest.mark.parametrize("attempt", range(5))
	def test_a_game_between_random_players_ends_with_a_result(
		self,
		capsys,
		attempt: int,
	) -> None:
		game = ConnectFourGame()
		players = {FIRST: "random", SECOND: "random"}
		ais = {FIRST: None, SECOND: None}

		winner = main_module.play_game(
			game,
			players,
			ais,
			delay=0,
			quiet=True,
		)

		output = capsys.readouterr().out.strip()

		assert winner in (None, FIRST, SECOND)
		assert output.endswith("wins!") or output.endswith("draw!")

	def test_quiet_mode_prints_no_boards(self, capsys) -> None:
		game = ConnectFourGame()
		players = {FIRST: "random", SECOND: "random"}
		ais = {FIRST: None, SECOND: None}

		main_module.play_game(game, players, ais, delay=0, quiet=True)

		assert len(capsys.readouterr().out.strip().splitlines()) == 1

	def test_collects_statistics_for_searching_players_only(self) -> None:
		game = ConnectFourGame()
		args = parse(
			f"--{FIRST_PREFIX}-player",
			"minimax",
			f"--{SECOND_PREFIX}-player",
			"random",
			"--max-depth",
			"2",
		)
		players, ais, _ = main_module.create_players(game, args)
		totals = {
			FIRST: main_module.defaultdict(list),
			SECOND: main_module.defaultdict(list),
		}

		main_module.play_game(
			game,
			players,
			ais,
			delay=0,
			statistics_totals=totals,
			quiet=True,
		)

		assert len(totals[FIRST]["search_time"]) > 0
		assert "nodes_visited" in totals[FIRST]
		assert not totals[SECOND]


def play(capsys, first, second, *arguments):
	"""Play one game with the board printed, and return its output."""
	run(
		f"--{FIRST_PREFIX}-player",
		first,
		f"--{SECOND_PREFIX}-player",
		second,
		"--max-depth",
		"1",
		"--delay",
		"0",
		*arguments,
	)

	return capsys.readouterr().out


class TestTurnsAreAnnounced:
	@pytest.mark.parametrize("attempt", range(5))
	def test_the_current_player_is_printed_on_every_turn(
		self,
		capsys,
		attempt: int,
	) -> None:
		lines = play(capsys, "random", "random").splitlines()
		turns = [
			index for index, line in enumerate(lines)
			if line.startswith("Turn: ")
		]

		assert turns
		assert lines[turns[0]] == "Turn: 1"

		for index in turns:
			assert lines[index + 1].startswith("Current Player: ")

	def test_the_first_turn_names_the_player_who_moves_first(
		self,
		capsys,
	) -> None:
		lines = play(capsys, "random", "random").splitlines()
		first = lines.index("Turn: 1")

		assert lines[first + 1] == (
			f"Current Player: {FIRST.name.title()} (random) ({FIRST.name})"
		)

	def test_the_game_over_turn_has_no_current_player(self, capsys) -> None:
		lines = play(capsys, "random", "random").splitlines()
		over = lines.index("Game Over")

		assert not lines[over + 1].startswith("Current Player")
		assert not any(
			line.startswith("Current Player") for line in lines[over:]
		)

	def test_there_is_a_turn_for_every_move_but_the_last(
		self,
		capsys,
	) -> None:
		output = play(capsys, "random", "random")
		moves = [
			int(line.split(": ")[1])
			for line in output.splitlines()
			if line.startswith("Moves played: ")
		][-1]
		turns = [
			line for line in output.splitlines()
			if line.startswith("Turn: ")
		]

		assert len(turns) == moves

	def test_the_piece_is_printed_after_the_player(self, capsys) -> None:
		output = play(capsys, "random", "random")
		names = [
			line for line in output.splitlines()
			if line.startswith("Current Player: ")
		]

		assert names
		assert all(
			re.fullmatch(r"Current Player: \w+ \(\w+\) \([A-Z]+\)", line)
			for line in names
		)

	@pytest.mark.parametrize("player_type", ["minimax", "negamax"])
	def test_the_label_is_the_algorithm_of_the_player(
		self,
		capsys,
		player_type: str,
	) -> None:
		output = play(capsys, player_type, "random")
		names = " ".join(
			line for line in output.splitlines()
			if line.startswith("Current Player: ")
		)
		other = "negamax" if player_type == "minimax" else "minimax"

		assert f"({player_type})" in names
		assert other not in names

	def test_both_algorithms_are_labelled_in_one_game(self, capsys) -> None:
		output = play(capsys, "negamax", "minimax")

		assert f"{FIRST.name.title()} (negamax)" in output
		assert f"{SECOND.name.title()} (minimax)" in output

	def test_the_winner_is_named_with_its_algorithm(self, capsys) -> None:
		output = play(capsys, "negamax", "negamax")

		assert "(negamax)" in output.strip().splitlines()[-1] or (
			"draw" in output.strip().splitlines()[-1]
		)
		assert "minimax" not in output


class TestMainSmoke:
	"""Run whole games to check that every feature works together.

	These only check that the games finish without raising. They do not
	check who wins or what is printed.
	"""

	def test_minimax_against_minimax(self) -> None:
		run_main()

	def test_minimax_against_random(self) -> None:
		run(
			f"--{FIRST_PREFIX}-player",
			"minimax",
			f"--{SECOND_PREFIX}-player",
			"random",
			"--max-depth",
			"2",
			"--delay",
			"0",
			"--quiet",
		)

	def test_random_against_random(self) -> None:
		run(
			f"--{FIRST_PREFIX}-player",
			"random",
			f"--{SECOND_PREFIX}-player",
			"random",
			"--delay",
			"0",
			"--quiet",
		)

	@pytest.mark.parametrize("player_type", ["minimax", "negamax"])
	def test_both_algorithms(self, player_type: str) -> None:
		run(
			f"--{FIRST_PREFIX}-player",
			player_type,
			f"--{SECOND_PREFIX}-player",
			player_type,
			"--max-depth",
			"2",
			"--delay",
			"0",
			"--quiet",
			"--alpha-beta",
		)

	def test_negamax_against_minimax(self) -> None:
		run(
			f"--{FIRST_PREFIX}-player",
			"negamax",
			f"--{SECOND_PREFIX}-player",
			"minimax",
			"--max-depth",
			"2",
			"--delay",
			"0",
			"--quiet",
		)

	@pytest.mark.parametrize("ordering", ["none", *ORDERINGS])
	def test_alpha_beta_with_evaluator_and_move_ordering(
		self,
		ordering: str,
	) -> None:
		run_main(
			"--alpha-beta",
			"--evaluator",
			"--move-ordering",
			ordering,
		)

	def test_transposition_table(self) -> None:
		run_main("--use-canonicalization", "--use-transposition-table")

	def test_transposition_table_with_dependency_tracking(self) -> None:
		run_main(
			"--alpha-beta",
			"--use-canonicalization",
			"--use-transposition-table",
			"--dependency-tracking",
		)

	def test_iterative_deepening_with_a_time_limit(self) -> None:
		run_main(
			"--max-depth",
			"none",
			"--iterative-deepening",
			"--time-limit-seconds",
			"0.05",
			"--alpha-beta",
		)

	def test_a_node_limit(self) -> None:
		run_main("--max-depth", "9", "--node-limit", "200")

	def test_a_beam_search(self) -> None:
		run_main("--max-depth", "5", "--beam-width", "2", "--alpha-beta")

	def test_a_beam_search_for_one_player(self) -> None:
		run_main(f"--{FIRST_PREFIX}-beam-width", "2")

	@pytest.mark.parametrize("ordering", sorted(ORDERINGS))
	def test_players_with_different_settings(self, ordering: str) -> None:
		run_main(
			f"--{FIRST_PREFIX}-max-depth",
			"3",
			f"--{SECOND_PREFIX}-max-depth",
			"1",
			f"--{FIRST_PREFIX}-alpha-beta",
			f"--{SECOND_PREFIX}-evaluator",
			f"--{SECOND_PREFIX}-move-ordering",
			ordering,
		)

	def test_several_games_print_the_match_summary(self, capsys) -> None:
		run_main(
			"--games",
			"2",
			"--use-canonicalization",
			"--use-transposition-table",
		)

		output = capsys.readouterr().out

		assert "MATCH RESULTS" in output
		assert "Games played:" in output
		assert "TRANSPOSITION TABLE SIZES" in output

	def test_a_single_game_prints_no_match_summary(self, capsys) -> None:
		run_main()

		assert "MATCH RESULTS" not in capsys.readouterr().out

	def test_games_share_the_transposition_table(self, capsys) -> None:
		run_main(
			"--games",
			"2",
			"--use-canonicalization",
			"--use-transposition-table",
		)

		sizes = capsys.readouterr().out.split(
			"TRANSPOSITION TABLE SIZES",
		)[1]

		assert f"{FIRST.name}: 0" not in sizes
		assert f"{SECOND.name}: 0" not in sizes
