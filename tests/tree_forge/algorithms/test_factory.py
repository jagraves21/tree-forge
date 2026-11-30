import warnings
from dataclasses import asdict
from threading import Event

import pytest

from tree_forge import CanonicalPosition
from tree_forge.algorithms.factory import (
	SearchConfigurationWarning,
	_ExactCanonicalizer,
	create_search,
)
from tree_forge.algorithms.minimax import Minimax
from tree_forge.algorithms.negamax import Negamax
from tree_forge.caching import TranspositionTable
from tree_forge.core.models import (
	SearchAlgorithm,
	SearchLimits,
	SearchTerminationReason,
)

from .conftest import (
	PrefixingCanonicalizer,
	ReversingMoveOrdering,
	TableEvaluator,
	TreeCanonicalizer,
	TreeGame,
	TreeMove,
)

ALGORITHMS = [SearchAlgorithm.MINIMAX, SearchAlgorithm.NEGAMAX]


class MergingCanonicalizer(TreeCanonicalizer):
	"""Canonicalizer that treats the nodes a and b as the same position."""

	MERGED = {"a": "ab", "b": "ab"}

	def canonicalize(self, state) -> CanonicalPosition:
		node = self.MERGED.get(state.node, state.node)

		return CanonicalPosition(
			key=(node, state.current_player),
			to_canonical_move=lambda move: move,
			from_canonical_move=lambda move: move,
		)

	def canonical_position_key(self, state):
		return self.canonicalize(state).key


def create(game: TreeGame, **settings):
	"""Create a search of depth 2 that scores the terminal positions."""
	settings.setdefault("max_depth", 2)
	settings.setdefault("evaluator", TableEvaluator(terminal_scores=game.scores))

	return create_search(game, **settings)


def summary(result) -> dict:
	"""Everything a search reports, except how long it took."""
	statistics = asdict(result.statistics)
	statistics.pop("elapsed_time_seconds")

	return {
		"best_move": result.best_move,
		"score": result.score,
		"completed": result.completed,
		**statistics,
	}


def warnings_of(call):
	"""Return the warnings that a call issues, and its result."""
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")

		result = call()

	return result, [w for w in caught if w.category is not DeprecationWarning]


class TestAlgorithm:
	def test_minimax_creates_a_minimax(self, game: TreeGame) -> None:
		search = create(game, algorithm=SearchAlgorithm.MINIMAX)

		assert type(search) is Minimax

	def test_negamax_creates_a_negamax(self, game: TreeGame) -> None:
		search = create(game, algorithm=SearchAlgorithm.NEGAMAX)

		assert type(search) is Negamax

	def test_negamax_is_the_default(self, game: TreeGame) -> None:
		assert type(create(game)) is Negamax

	def test_an_unknown_algorithm_is_rejected(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="Unsupported search algorithm"):
			create(game, algorithm="annealing")

	def test_a_beam_is_not_an_algorithm_of_its_own(self) -> None:
		assert not hasattr(SearchAlgorithm, "BEAM")


class TestLimits:
	def test_the_defaults_are_those_of_search_limits(
		self,
		game: TreeGame,
	) -> None:
		search = create_search(game)

		assert search.limits == SearchLimits()

	def test_the_limits_are_passed_on(self, game: TreeGame) -> None:
		event = Event()

		search = create(
			game,
			max_depth=3,
			time_limit_seconds=2.5,
			node_limit=50,
			cancellation_event=event,
		)

		assert search.limits.max_depth == 3
		assert search.limits.time_limit_seconds == 2.5
		assert search.limits.node_limit == 50
		assert search.limits.cancellation_event is event

	def test_no_depth_limit_is_possible(self, game: TreeGame) -> None:
		search = create(game, max_depth=None)

		assert search.limits.max_depth is None

	@pytest.mark.parametrize(
		"setting",
		[
			{"max_depth": 0},
			{"time_limit_seconds": 0},
			{"node_limit": 0},
		],
	)
	def test_invalid_limits_are_rejected(
		self,
		game: TreeGame,
		setting: dict,
	) -> None:
		with pytest.raises(ValueError):
			create(game, **setting)

	@pytest.mark.parametrize("algorithm", ALGORITHMS)
	def test_the_node_limit_is_enforced(
		self,
		game: TreeGame,
		algorithm: SearchAlgorithm,
	) -> None:
		result = create(game, algorithm=algorithm, node_limit=3).search(
			game.initial_state()
		)

		assert result.statistics.nodes_visited == 3
		assert result.termination_reason is SearchTerminationReason.NODE_LIMIT

	def test_the_time_limit_is_enforced(self, game: TreeGame) -> None:
		ticks = iter(range(100))
		search = create(
			game,
			time_limit_seconds=3.0,
			clock=lambda: float(next(ticks)),
		)

		result = search.search(game.initial_state())

		assert result.termination_reason is SearchTerminationReason.TIME_LIMIT
		assert result.statistics.nodes_visited == 2

	def test_the_cancellation_event_is_enforced(self, game: TreeGame) -> None:
		event = Event()
		event.set()

		result = create(game, cancellation_event=event).search(
			game.initial_state()
		)

		assert result.termination_reason is SearchTerminationReason.CANCELLED

	def test_a_limit_is_enough_for_iterative_deepening(
		self,
		game: TreeGame,
	) -> None:
		search = create(
			game,
			max_depth=None,
			node_limit=100,
			iterative_deepening=True,
		)

		assert search.iterative_deepening is True

	def test_iterative_deepening_without_any_limit_is_rejected(
		self,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="Iterative deepening"):
			create(game, max_depth=None, iterative_deepening=True)


class TestSettingsAreOnTheSearch:
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("deepening", [False, True])
	@pytest.mark.parametrize("algorithm", ALGORITHMS)
	def test_the_settings_are_passed_on(
		self,
		game: TreeGame,
		alpha_beta: bool,
		deepening: bool,
		algorithm: SearchAlgorithm,
	) -> None:
		search = create(
			game,
			algorithm=algorithm,
			alpha_beta=alpha_beta,
			iterative_deepening=deepening,
		)

		assert search.alpha_beta is alpha_beta
		assert search.iterative_deepening is deepening

	def test_the_beam_width_is_passed_on(self, game: TreeGame) -> None:
		assert create(game, beam_width=3).beam_width == 3

	def test_the_parts_are_passed_on(self, game: TreeGame) -> None:
		evaluator = TableEvaluator(terminal_scores=game.scores)
		ordering = ReversingMoveOrdering()
		clock = iter([0.0, 1.0]).__next__

		search = create(
			game,
			evaluator=evaluator,
			move_ordering=ordering,
			clock=clock,
		)

		assert search.game is game
		assert search.evaluator is evaluator
		assert search.move_ordering is ordering
		assert search.clock is clock

	def test_every_setting_is_off_by_default(self, game: TreeGame) -> None:
		search = create_search(game)

		assert search.alpha_beta is False
		assert search.iterative_deepening is False
		assert search.beam_width is None
		assert search.canonicalizer is None
		assert search.transposition_table is None
		assert search.move_ordering is None
		assert search.clock is None

	def test_nothing_is_warned_about_by_default(self, game: TreeGame) -> None:
		_, caught = warnings_of(lambda: create_search(game))

		assert caught == []


class TestSearchesLikeTheClasses:
	@pytest.mark.parametrize("alpha_beta", [False, True])
	@pytest.mark.parametrize("deepening", [False, True])
	@pytest.mark.parametrize(
		("algorithm", "cls"),
		[
			(SearchAlgorithm.MINIMAX, Minimax),
			(SearchAlgorithm.NEGAMAX, Negamax),
		],
	)
	def test_the_result_is_the_same(
		self,
		deep_game: TreeGame,
		alpha_beta: bool,
		deepening: bool,
		algorithm: SearchAlgorithm,
		cls,
	) -> None:
		def evaluator():
			return TableEvaluator(terminal_scores=deep_game.scores)

		created = create_search(
			deep_game,
			algorithm=algorithm,
			max_depth=3,
			alpha_beta=alpha_beta,
			iterative_deepening=deepening,
			evaluator=evaluator(),
		).search(deep_game.initial_state())

		direct = cls(
			deep_game,
			evaluator=evaluator(),
			limits=SearchLimits(max_depth=3),
			alpha_beta=alpha_beta,
			iterative_deepening=deepening,
		).search(deep_game.initial_state())

		assert summary(created) == summary(direct)

	def test_a_beam_search_is_the_same_as_the_class_with_a_beam(
		self,
		deep_game: TreeGame,
	) -> None:
		def evaluator():
			return TableEvaluator(terminal_scores=deep_game.scores)

		created = create_search(
			deep_game,
			max_depth=3,
			beam_width=1,
			evaluator=evaluator(),
		).search(deep_game.initial_state())

		direct = Negamax(
			deep_game,
			evaluator=evaluator(),
			limits=SearchLimits(max_depth=3),
			beam_width=1,
		).search(deep_game.initial_state())

		assert summary(created) == summary(direct)
		assert created.statistics.nodes_visited < 15

	@pytest.mark.parametrize("algorithm", ALGORITHMS)
	def test_a_table_gives_the_same_result_as_the_class(
		self,
		deep_game: TreeGame,
		algorithm: SearchAlgorithm,
	) -> None:
		cls = Minimax if algorithm is SearchAlgorithm.MINIMAX else Negamax

		created = create_search(
			deep_game,
			algorithm=algorithm,
			max_depth=3,
			alpha_beta=True,
			use_transposition_table=True,
			use_canonicalization=True,
			evaluator=TableEvaluator(terminal_scores=deep_game.scores),
			canonicalizer=TreeCanonicalizer(),
		).search(deep_game.initial_state())

		direct = cls(
			deep_game,
			evaluator=TableEvaluator(terminal_scores=deep_game.scores),
			limits=SearchLimits(max_depth=3),
			alpha_beta=True,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=TranspositionTable(),
		).search(deep_game.initial_state())

		assert summary(created) == summary(direct)


class TestTranspositionTable:
	def test_a_table_is_created_with_a_canonicalizer(
		self,
		game: TreeGame,
	) -> None:
		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=TreeCanonicalizer(),
		)

		assert isinstance(search.transposition_table, TranspositionTable)
		assert search.transposition_table.dependency_tracking is False

	def test_each_search_gets_its_own_table(self, game: TreeGame) -> None:
		canonicalizer = TreeCanonicalizer()

		first = create(
			game,
			use_transposition_table=True,
			canonicalizer=canonicalizer,
		)
		second = create(
			game,
			use_transposition_table=True,
			canonicalizer=canonicalizer,
		)

		assert first.transposition_table is not second.transposition_table

	def test_a_given_table_is_used(self, game: TreeGame) -> None:
		table = TranspositionTable()

		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=table,
		)

		assert search.transposition_table is table

	def test_the_table_is_filled_by_the_search(self, game: TreeGame) -> None:
		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=TreeCanonicalizer(),
		)

		statistics = search.search(game.initial_state()).statistics

		assert statistics.transposition_table_size == 7
		assert statistics.transposition_table_stores == 7

	def test_without_the_setting_there_is_no_table(
		self,
		game: TreeGame,
	) -> None:
		search = create(game)

		assert search.transposition_table is None
		assert search.canonicalizer is None

	def test_the_table_statistics_are_not_measured_without_a_table(
		self,
		game: TreeGame,
	) -> None:
		statistics = create(game).search(game.initial_state()).statistics

		assert statistics.transposition_table_hits is None
		assert statistics.transposition_table_size is None

	def test_a_table_needs_a_canonicalizer(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="needs a canonicalizer"):
			create(game, use_transposition_table=True)

	def test_a_given_table_needs_a_canonicalizer(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="needs a canonicalizer"):
			create(
				game,
				use_transposition_table=True,
				transposition_table=TranspositionTable(),
			)

	def test_a_canonicalizer_alone_is_rejected(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="only used with a transposition"):
			create(game, canonicalizer=TreeCanonicalizer())

	def test_a_canonicalizer_with_the_table_off_is_rejected(
		self,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="use_transposition_table is off"):
			create(
				game,
				use_transposition_table=False,
				canonicalizer=TreeCanonicalizer(),
			)

	def test_a_canonicalizer_is_never_the_reason_for_a_table(
		self,
		game: TreeGame,
	) -> None:
		with warnings.catch_warnings():
			warnings.simplefilter("error")

			with pytest.raises(ValueError):
				create(game, canonicalizer=TreeCanonicalizer())


class TestDependencyTracking:
	def test_a_created_table_tracks_dependencies_on_request(
		self,
		game: TreeGame,
	) -> None:
		search = create(
			game,
			use_transposition_table=True,
			dependency_tracking=True,
			canonicalizer=TreeCanonicalizer(),
		)

		assert search.transposition_table.dependency_tracking is True

	def test_the_tracking_is_measured(self, game: TreeGame) -> None:
		search = create(
			game,
			use_transposition_table=True,
			dependency_tracking=True,
			canonicalizer=TreeCanonicalizer(),
		)

		statistics = search.search(game.initial_state()).statistics

		assert statistics.transposition_table_invalidations == 0
		assert statistics.transposition_table_refreshes == 0

	def test_it_is_off_for_a_created_table_by_default(
		self,
		game: TreeGame,
	) -> None:
		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=TreeCanonicalizer(),
		)

		assert search.transposition_table.dependency_tracking is False

	def test_a_given_table_that_tracks_is_accepted(
		self,
		game: TreeGame,
	) -> None:
		table = TranspositionTable(dependency_tracking=True)

		search = create(
			game,
			use_transposition_table=True,
			dependency_tracking=True,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=table,
		)

		assert search.transposition_table is table

	def test_a_given_table_keeps_its_own_tracking(
		self,
		game: TreeGame,
	) -> None:
		table = TranspositionTable(dependency_tracking=True)

		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=TreeCanonicalizer(),
			transposition_table=table,
		)

		assert search.transposition_table.dependency_tracking is True

	def test_a_given_table_that_does_not_track_conflicts_with_it(
		self,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError, match="does not track dependencies"):
			create(
				game,
				use_transposition_table=True,
				dependency_tracking=True,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=TranspositionTable(),
			)


class TestBeamSearchConflicts:
	"""A beam search never uses a table, so any request for one is an error."""

	def test_a_beam_alone_works(self, game: TreeGame) -> None:
		search = create(game, beam_width=2)

		result = search.search(game.initial_state())

		assert result.completed is True
		assert result.statistics.transposition_table_size is None

	@pytest.mark.parametrize(
		"setting",
		[
			{"use_transposition_table": True},
			{"use_canonicalization": True},
			{"dependency_tracking": True},
			{"transposition_table": TranspositionTable()},
		],
	)
	def test_a_request_for_a_table_is_an_error(
		self,
		game: TreeGame,
		setting: dict,
	) -> None:
		with pytest.raises(ValueError, match="Beam search"):
			create(
				game,
				beam_width=2,
				canonicalizer=TreeCanonicalizer(),
				**setting,
			)

	def test_a_canonicalizer_is_an_error_too(self, game: TreeGame) -> None:
		with pytest.raises(ValueError, match="canonicalizer"):
			create(game, beam_width=2, canonicalizer=TreeCanonicalizer())

	def test_the_message_names_the_settings_involved(
		self,
		game: TreeGame,
	) -> None:
		with pytest.raises(ValueError) as raised:
			create(
				game,
				beam_width=2,
				use_transposition_table=True,
				dependency_tracking=True,
				canonicalizer=TreeCanonicalizer(),
			)

		message = str(raised.value)

		assert "use_transposition_table" in message
		assert "dependency_tracking" in message
		assert "canonicalizer" in message

	@pytest.mark.parametrize("algorithm", ALGORITHMS)
	def test_both_algorithms_have_a_beam(
		self,
		game: TreeGame,
		algorithm: SearchAlgorithm,
	) -> None:
		assert create(game, algorithm=algorithm, beam_width=2).beam_width == 2

	def test_a_conflict_is_an_error_not_a_warning(self, game: TreeGame) -> None:
		def attempt():
			with pytest.raises(ValueError):
				create(
					game,
					beam_width=2,
					use_canonicalization=True,
					canonicalizer=TreeCanonicalizer(),
				)

		_, caught = warnings_of(attempt)

		assert caught == []


class TestDependenciesAreResolvedWithAWarning:
	"""A setting that needs the table switches it on, and says so."""

	@pytest.mark.parametrize(
		("setting", "name"),
		[
			({"use_canonicalization": True}, "use_canonicalization"),
			({"dependency_tracking": True}, "dependency_tracking"),
			(
				{"transposition_table": TranspositionTable(dependency_tracking=True)},
				"transposition_table",
			),
		],
	)
	def test_the_table_is_switched_on(
		self,
		game: TreeGame,
		setting: dict,
		name: str,
	) -> None:
		search, caught = warnings_of(
			lambda: create(game, canonicalizer=TreeCanonicalizer(), **setting)
		)

		assert isinstance(search.transposition_table, TranspositionTable)
		assert len(caught) == 1
		assert caught[0].category is SearchConfigurationWarning
		assert name in str(caught[0].message)
		assert "use_transposition_table" in str(caught[0].message)

	def test_every_setting_that_needed_it_is_named(
		self,
		game: TreeGame,
	) -> None:
		_, caught = warnings_of(
			lambda: create(
				game,
				use_canonicalization=True,
				dependency_tracking=True,
				canonicalizer=TreeCanonicalizer(),
			)
		)

		message = str(caught[0].message)

		assert len(caught) == 1
		assert "use_canonicalization" in message
		assert "dependency_tracking" in message

	def test_a_tracking_table_is_created_when_tracking_is_asked_for(
		self,
		game: TreeGame,
	) -> None:
		search, _ = warnings_of(
			lambda: create(
				game,
				dependency_tracking=True,
				canonicalizer=TreeCanonicalizer(),
			)
		)

		assert search.transposition_table.dependency_tracking is True

	def test_a_given_table_is_the_one_used(self, game: TreeGame) -> None:
		table = TranspositionTable()

		search, _ = warnings_of(
			lambda: create(
				game,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=table,
			)
		)

		assert search.transposition_table is table

	def test_there_is_no_warning_when_the_table_is_switched_on(
		self,
		game: TreeGame,
	) -> None:
		_, caught = warnings_of(
			lambda: create(
				game,
				use_transposition_table=True,
				use_canonicalization=True,
				dependency_tracking=True,
				canonicalizer=TreeCanonicalizer(),
			)
		)

		assert caught == []

	def test_the_warning_points_at_the_caller(self, game: TreeGame) -> None:
		_, caught = warnings_of(
			lambda: create_search(
				game,
				use_canonicalization=True,
				canonicalizer=TreeCanonicalizer(),
			)
		)

		assert caught[0].filename == __file__

	def test_the_warning_is_a_user_warning(self) -> None:
		assert issubclass(SearchConfigurationWarning, UserWarning)

	def test_the_warning_can_be_turned_into_an_error(
		self,
		game: TreeGame,
	) -> None:
		with warnings.catch_warnings():
			warnings.simplefilter("error", SearchConfigurationWarning)

			with pytest.raises(SearchConfigurationWarning):
				create(
					game,
					use_canonicalization=True,
					canonicalizer=TreeCanonicalizer(),
				)

	def test_a_table_that_cannot_be_created_is_an_error_not_a_warning(
		self,
		game: TreeGame,
	) -> None:
		def attempt():
			with pytest.raises(ValueError, match="needs a canonicalizer"):
				create(game, use_canonicalization=True)

		_, caught = warnings_of(attempt)

		assert caught == []

	def test_the_search_works_after_the_table_was_switched_on(
		self,
		game: TreeGame,
	) -> None:
		search, _ = warnings_of(
			lambda: create(
				game,
				use_canonicalization=True,
				canonicalizer=TreeCanonicalizer(),
			)
		)

		statistics = search.search(game.initial_state()).statistics

		assert statistics.transposition_table_size == 7


class TestTheClassesEnforceTheirOwnRequirements:
	"""The search classes raise for the same problems, without a factory."""

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_a_table_needs_a_canonicalizer(self, game: TreeGame, cls) -> None:
		with pytest.raises(ValueError, match="canonicalizer is required"):
			cls(game, transposition_table=TranspositionTable())

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_a_canonicalizer_needs_a_table(self, game: TreeGame, cls) -> None:
		with pytest.raises(ValueError, match="table is required"):
			cls(game, canonicalizer=TreeCanonicalizer())

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_a_beam_cannot_have_a_table(self, game: TreeGame, cls) -> None:
		with pytest.raises(ValueError, match="[Bb]eam"):
			cls(
				game,
				beam_width=2,
				canonicalizer=TreeCanonicalizer(),
				transposition_table=TranspositionTable(),
			)

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_a_beam_cannot_have_a_canonicalizer(
		self,
		game: TreeGame,
		cls,
	) -> None:
		with pytest.raises(ValueError, match="[Bb]eam"):
			cls(game, beam_width=2, canonicalizer=TreeCanonicalizer())

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_deepening_needs_a_limit(self, game: TreeGame, cls) -> None:
		with pytest.raises(ValueError, match="Iterative deepening"):
			cls(
				game,
				limits=SearchLimits(max_depth=None),
				iterative_deepening=True,
			)

	@pytest.mark.parametrize("cls", [Minimax, Negamax])
	def test_the_classes_do_not_switch_anything_on(
		self,
		game: TreeGame,
		cls,
	) -> None:
		_, caught = warnings_of(lambda: cls(game))

		assert caught == []


class TestCanonicalization:
	def run(self, game: TreeGame, canonicalization: bool):
		table = TranspositionTable()

		search = create(
			game,
			use_transposition_table=True,
			use_canonicalization=canonicalization,
			canonicalizer=MergingCanonicalizer(),
			transposition_table=table,
		)

		return search, table, search.search(game.initial_state())

	def test_with_canonicalization_the_canonicalizer_is_used_as_it_is(
		self,
		game: TreeGame,
	) -> None:
		search, _, _ = self.run(game, True)

		assert isinstance(search.canonicalizer, MergingCanonicalizer)

	def test_without_it_the_canonicalizer_is_wrapped(
		self,
		game: TreeGame,
	) -> None:
		search, _, _ = self.run(game, False)

		assert isinstance(search.canonicalizer, _ExactCanonicalizer)

	def test_equivalent_positions_share_an_entry_with_canonicalization(
		self,
		game: TreeGame,
	) -> None:
		_, table, _ = self.run(game, True)

		# a and b are one position, with player 2 to move.
		assert table.get(("ab", 2)) is not None
		assert table.get(("a", 2)) is None
		assert table.get(("b", 2)) is None

	def test_positions_keep_their_own_entries_without_it(
		self,
		game: TreeGame,
	) -> None:
		_, table, _ = self.run(game, False)

		assert table.get(("a", 2)) is not None
		assert table.get(("b", 2)) is not None
		assert table.get(("ab", 2)) is None

	def test_the_moves_are_not_transformed_without_it(
		self,
		game: TreeGame,
	) -> None:
		table = TranspositionTable()

		search = create(
			game,
			use_transposition_table=True,
			canonicalizer=PrefixingCanonicalizer(),
			transposition_table=table,
		)

		search.search(game.initial_state())

		# PrefixingCanonicalizer renames moves in canonicalize(), which is
		# not used, so the stored best move is the move itself.
		assert table.get(("root", 1)).best_move == TreeMove("a")

	def test_the_moves_are_transformed_with_it(self, game: TreeGame) -> None:
		table = TranspositionTable()

		search = create(
			game,
			use_transposition_table=True,
			use_canonicalization=True,
			canonicalizer=PrefixingCanonicalizer(),
			transposition_table=table,
		)

		search.search(game.initial_state())

		assert table.get(("root", 1)).best_move == TreeMove("canonical:a")


class TestExactCanonicalizer:
	def test_the_key_is_the_exact_key(self, game: TreeGame) -> None:
		inner = MergingCanonicalizer()
		exact = _ExactCanonicalizer(inner)
		state = game.initial_state()

		assert exact.position_key(state) == inner.position_key(state)
		assert exact.position_hash(state) == inner.position_hash(state)

	def test_symmetries_are_ignored(self, game: TreeGame) -> None:
		inner = MergingCanonicalizer()
		exact = _ExactCanonicalizer(inner)
		state = game.initial_state()

		game.make_move(state, TreeMove("a"))

		assert inner.canonical_position_key(state) == ("ab", 2)
		assert exact.canonical_position_key(state) == ("a", 2)
		assert exact.canonicalize(state).key == ("a", 2)

	def test_the_move_transformations_are_the_identity(
		self,
		game: TreeGame,
	) -> None:
		exact = _ExactCanonicalizer(PrefixingCanonicalizer())
		position = exact.canonicalize(game.initial_state())

		assert position.to_canonical_move(TreeMove("a")) == TreeMove("a")
		assert position.from_canonical_move(TreeMove("a")) == TreeMove("a")
