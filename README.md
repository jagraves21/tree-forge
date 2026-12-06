# TreeForge

A modular, general-purpose Python game search framework for deterministic, turn-based, two-player, zero-sum games.

## Goals

TreeForge aims to provide a clear, extensible, and efficient foundation for game-search algorithms.

Planned capabilities include:

- Minimax and Negamax.
- Alpha-beta pruning.
- Iterative deepening.
- Beam search.
- Transposition tables.
- Position hashing.
- Optional position canonicalization.
- Configurable evaluation and move ordering.
- Evaluators that value every position, terminal ones included.
- Search limits and cancellation.
- Search statistics.

## Creating a Search

`create_search()` builds a `Minimax` or a `Negamax` from individual settings:

```python
search = create_search(
	game,
	algorithm=SearchAlgorithm.NEGAMAX,
	max_depth=None,
	time_limit_seconds=1.0,
	alpha_beta=True,
	iterative_deepening=True,
	use_transposition_table=True,
	dependency_tracking=True,
	evaluator=evaluator,
	canonicalizer=canonicalizer,
	move_ordering=ordering,
)
```

Every setting is off unless it is asked for, and the limits have the defaults
of `SearchLimits`. `algorithm` is `MINIMAX` or `NEGAMAX`, and `beam_width` turns
either of them into a beam search.

The search classes enforce their own requirements, and `create_search()` checks
the same things before it creates one:

- A transposition table needs a canonicalizer, which identifies the positions,
  and a canonicalizer needs a table to identify them in. Neither is created for
  the other.
- A beam search never uses a table, because its scores are not exact. Asking for
  both is an error, whichever setting asks for the table.
- Iterative deepening without a depth limit needs another limit.
- With a table that is passed in, `dependency_tracking=True` needs a table that
  tracks dependencies, because that is decided when the table is created.

These are errors (`ValueError`) in the classes and in `create_search()`, and
nothing is changed to make a combination work.

`create_search()` does resolve one kind of dependency, and says so. The table
settings `use_canonicalization` (use the canonicalizer's symmetries instead of
exact keys), `dependency_tracking` and `transposition_table` all need a table.
If `use_transposition_table` is off, `create_search()` switches it on and issues
a `SearchConfigurationWarning` that names the settings that needed it. A
canonicalizer on its own does not count: with nothing that needs a table, it is
an error. Set `use_transposition_table=True` to avoid the warning, or turn the
warning into an error with the `warnings` module.

`create_search()` creates a new table for each search. Pass `transposition_table=`
to share one between searches. Dependency tracking is a setting of the table, so
a table that is passed keeps its own, and `dependency_tracking` only decides
whether a table that `create_search()` creates tracks dependencies.

## Minimax and Negamax

`Minimax` and `Negamax` are two formulations of the same search. They take the
same arguments, find the same moves and scores, visit the same positions in the
same order and leave the same entries in the transposition table, with or
without alpha-beta pruning, limits, iterative deepening and caching.

They differ in how they keep score. `Minimax` values every position from the
root player's perspective and maximizes or minimizes depending on whose turn it
is. `Negamax` values every position from the perspective of the player to move
and negates a child's score on the way up. As a consequence, `Minimax` asks the
evaluator for the value of a position for the root player, and `Negamax` asks
for its value for the player to move there. Evaluators have to be zero-sum, so
both searches see the same values. Both support games in which the same player
moves twice in a row.

## Search Limits

`SearchLimits` bounds a search by depth, number of positions, time or an
external cancellation:

```python
limits = SearchLimits(
	max_depth=8,
	node_limit=100_000,
	time_limit_seconds=2.0,
	cancellation_event=stop,  # a threading.Event
)
```

The node limit is exact: a search never visits more positions than it
allows. The time limit and the cancellation event are checked before each
position is visited, so a search can overshoot them by the work of a single
position. When several limits are reached at once, cancellation wins over the
node limit, and the node limit wins over the time limit.

A search that a limit stops returns an incomplete result with
`completed == False` and the limit as its `termination_reason`. Its
`best_move` and `score` are the best root move that was searched completely
and its score. If no root move was finished, `best_move` is the first move
of the move ordering and `score` is `None`, so a position with legal moves
always gets a move. Interrupted searches leave the game state and the
transposition table consistent, so a table can be reused afterwards.

The elapsed time and the time limit are measured with `time.perf_counter`.
Pass `clock=` to a search to use another clock, for example to test time
limits without waiting.

## Iterative Deepening

With `iterative_deepening=True` a search first looks one move ahead, then two,
and so on up to the depth limit:

```python
search = Minimax(
	game,
	limits=SearchLimits(max_depth=None, time_limit_seconds=1.0),
	alpha_beta=True,
	canonicalizer=canonicalizer,
	transposition_table=TranspositionTable(),
	iterative_deepening=True,
)
```

Every iteration searches the best move of the previous one first, which makes
alpha-beta pruning more effective, and all iterations share one transposition
table and one set of limits. A search that a limit stops returns the best move
of its last completed iteration, so a time or node limit always yields the
deepest answer that was finished. The statistics report that iteration in
`completed_depth` and the number of finished iterations in
`iterations_completed`.

If a stopped search had already searched the previous best move first and then
found a move that beats it at the greater depth, that move is returned
instead.

The search ends early when the root is solved, that is, when its score no
longer depends on the depth. Alpha-beta cutoffs below the root prevent a root
from being marked as solved, so alpha-beta searches usually run to the depth
limit. Without a depth limit, iterative deepening goes on until a limit stops
it, so it needs at least one other limit.

## Beam Search

With `beam_width`, `Minimax` and `Negamax` only search the `beam_width` moves
that the move ordering ranks first at every position, and never look at the
others:

```python
search = Negamax(
	game,
	limits=SearchLimits(max_depth=8),
	alpha_beta=True,
	move_ordering=ordering,
	beam_width=4,
)
```

This can make a search many times faster, but its scores are no longer exact:
a move that the ordering ranks low is never considered, however good it is.
The quality of the result is the quality of the move ordering. Without a move
ordering the beam keeps the first legal moves. Equal root moves are still
decided by their rank in the move ordering.

Alpha-beta pruning works inside the beam and does not change its result, and
beam search combines with limits and iterative deepening. A position whose
moves were dropped is never reported as solved, so a search with a beam only
ends iterative deepening early where nothing was dropped.

A beam cannot be combined with a transposition table or a canonicalizer,
because the table assumes that the scores it stores are exact and would be
corrupted by values that depend on the width of the beam.

## Outcomes and Evaluation

A `Game` reports whether a position is terminal and, if so, its `Outcome`
(`WIN`, `LOSS` or `DRAW`) relative to a given player. It never assigns
numbers. An `Evaluator` turns every position into a score, and searches
only compare those scores.

The default `Evaluator` values wins at positive infinity, losses at negative
infinity, and draws and nonterminal positions at 0.0. Subclass it and
override `evaluate_win`, `evaluate_loss`, `evaluate_draw` or
`evaluate_non_terminal` to prefer faster wins, value draws differently, or
add heuristics. Each receives the state, player, `ply` and remaining `depth`.

```python
class SoonerIsBetter(Evaluator):
	def evaluate_win(self, state, player, ply, depth):
		return 1000.0 - ply
```

Cached transposition-table scores are not adjusted for ply or depth, so
keeping ply or depth dependent values consistent is up to the evaluator.

## Project Structure

```text
tree-forge/
├── pyproject.toml
├── README.md
├── LICENSE
│
├── src/
│   └── tree_forge/
│       ├── __init__.py
│       │
│       ├── core/
│       │   ├── __init__.py
│       │   ├── interfaces.py
│       │   └── models.py
│       │
│       ├── algorithms/
│       │   ├── __init__.py
│       │   ├── _base.py
│       │   ├── _table.py
│       │   ├── factory.py
│       │   ├── minimax.py
│       │   ├── negamax.py
│       │   └── random_search.py
│       │
│       └── caching/
│           ├── __init__.py
│           ├── search_dependency_tracker.py
│           └── transposition_table.py
│
├── tests/
│
└── examples/
    ├── tic_tac_toe/
    │   ├── pyproject.toml
    │   ├── README.md
    │   └── src/
    │       └── tic_tac_toe/
    │
    └── connect_four/
        ├── pyproject.toml
        ├── README.md
        └── src/
            └── connect_four/
```

## Requirements

- Python 3.11+

## Installation

From the project root:

```bash
pip install -e ".[test]"
pip install -e ./examples/tic_tac_toe
pip install -e ./examples/connect_four
```

## Examples

Examples are maintained independently from the core package.

Each example has its own directory, dependencies, and installation instructions.

Available examples:

- [Tic-Tac-Toe](examples/tic_tac_toe/)
- [Connect Four](examples/connect_four/)

## Testing

Run the test suite with:

```bash
pytest
```

Tests mirror the source tree:

- `tests/tree_forge/` tests the package in `src/tree_forge/`, one test file per source file.
- `tests/examples/<game>/` holds every test for that example game: one test file per source file in `examples/<game>/src/<game>/`, plus `test_minimax*.py` files that check the search playing that game.

## Development Philosophy

Development priorities:

1. Correctness.
2. Clear interfaces and modularity.
3. Testability.
4. Extensibility.
5. Measurable performance.
6. Optimization based on benchmarks.

The framework will prioritize reliable reference implementations before introducing advanced search optimizations.

## License

TreeForge is distributed under the [MIT License](LICENSE).

