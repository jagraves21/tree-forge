from threading import Event

import pytest

from tree_forge.algorithms._base import _SearchBudget, _SearchInterrupted
from tree_forge.core.models import SearchLimits, SearchTerminationReason


class ManualClock:
	"""Clock that reports the time it was last set to, and counts its calls."""

	def __init__(self, now: float = 0.0) -> None:
		self.now = now
		self.calls = 0

	def __call__(self) -> float:
		self.calls += 1

		return self.now


def make_budget(clock: ManualClock | None = None, start_time=0.0, **limits):
	return _SearchBudget(
		SearchLimits(**limits),
		clock if clock is not None else ManualClock(),
		start_time,
	)


def interruption_of(budget: _SearchBudget, nodes_visited: int):
	with pytest.raises(_SearchInterrupted) as raised:
		budget.check(nodes_visited)

	return raised.value.reason


class TestSearchInterrupted:
	def test_it_carries_the_reason(self) -> None:
		interruption = _SearchInterrupted(SearchTerminationReason.TIME_LIMIT)

		assert interruption.reason is SearchTerminationReason.TIME_LIMIT

	def test_it_is_an_exception(self) -> None:
		assert issubclass(_SearchInterrupted, Exception)


class TestUnlimitedBudget:
	def test_a_search_without_limits_is_not_limited(self) -> None:
		assert make_budget(max_depth=3).limited is False

	def test_check_never_interrupts_it(self) -> None:
		budget = make_budget(max_depth=3)

		budget.check(0)
		budget.check(10**9)

	def test_the_clock_is_not_consulted(self) -> None:
		clock = ManualClock()
		budget = make_budget(clock, max_depth=3)

		budget.check(5)

		assert clock.calls == 0

	@pytest.mark.parametrize(
		"limits",
		[
			{"node_limit": 10},
			{"time_limit_seconds": 1.0},
			{"cancellation_event": Event()},
		],
	)
	def test_any_limit_makes_the_budget_limited(self, limits) -> None:
		assert make_budget(**limits).limited is True


class TestNodeLimit:
	def test_positions_up_to_the_limit_may_be_visited(self) -> None:
		budget = make_budget(node_limit=3)

		# The third position is entered with two visited positions.
		budget.check(0)
		budget.check(1)
		budget.check(2)

	def test_the_position_after_the_limit_is_refused(self) -> None:
		budget = make_budget(node_limit=3)

		assert interruption_of(budget, 3) is SearchTerminationReason.NODE_LIMIT

	def test_a_limit_of_one_allows_only_the_root(self) -> None:
		budget = make_budget(node_limit=1)

		budget.check(0)

		assert interruption_of(budget, 1) is SearchTerminationReason.NODE_LIMIT

	def test_counts_beyond_the_limit_are_refused_too(self) -> None:
		budget = make_budget(node_limit=3)

		assert interruption_of(budget, 50) is SearchTerminationReason.NODE_LIMIT


class TestTimeLimit:
	def test_the_deadline_is_the_start_time_plus_the_limit(self) -> None:
		clock = ManualClock()
		budget = make_budget(clock, start_time=10.0, time_limit_seconds=5.0)

		clock.now = 14.99
		budget.check(0)

		clock.now = 15.0

		assert interruption_of(budget, 0) is SearchTerminationReason.TIME_LIMIT

	def test_a_later_time_is_refused(self) -> None:
		clock = ManualClock(100.0)
		budget = make_budget(clock, start_time=10.0, time_limit_seconds=5.0)

		assert interruption_of(budget, 0) is SearchTerminationReason.TIME_LIMIT

	def test_the_clock_is_read_for_every_check(self) -> None:
		clock = ManualClock()
		budget = make_budget(clock, time_limit_seconds=5.0)

		budget.check(0)
		budget.check(1)
		budget.check(2)

		assert clock.calls == 3

	def test_the_clock_is_not_read_without_a_time_limit(self) -> None:
		clock = ManualClock()
		budget = make_budget(clock, node_limit=10)

		budget.check(1)

		assert clock.calls == 0


class TestCancellation:
	def test_an_unset_event_does_not_interrupt(self) -> None:
		budget = make_budget(cancellation_event=Event())

		budget.check(0)

	def test_a_set_event_interrupts(self) -> None:
		event = Event()
		budget = make_budget(cancellation_event=event)

		event.set()

		assert interruption_of(budget, 0) is SearchTerminationReason.CANCELLED

	def test_the_event_is_noticed_when_it_is_set_later(self) -> None:
		event = Event()
		budget = make_budget(cancellation_event=event)

		budget.check(0)
		budget.check(1)
		event.set()

		assert interruption_of(budget, 2) is SearchTerminationReason.CANCELLED


class TestPriority:
	def test_cancellation_wins_over_the_node_limit(self) -> None:
		event = Event()
		event.set()
		budget = make_budget(node_limit=1, cancellation_event=event)

		assert interruption_of(budget, 5) is SearchTerminationReason.CANCELLED

	def test_cancellation_wins_over_the_time_limit(self) -> None:
		event = Event()
		event.set()
		budget = make_budget(
			ManualClock(99.0),
			time_limit_seconds=1.0,
			cancellation_event=event,
		)

		assert interruption_of(budget, 0) is SearchTerminationReason.CANCELLED

	def test_the_node_limit_wins_over_the_time_limit(self) -> None:
		budget = make_budget(
			ManualClock(99.0),
			node_limit=1,
			time_limit_seconds=1.0,
		)

		assert interruption_of(budget, 1) is SearchTerminationReason.NODE_LIMIT
