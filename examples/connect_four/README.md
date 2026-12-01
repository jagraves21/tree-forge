# Connect Four

A Connect Four implementation demonstrating the TreeForge game interface and search capabilities.

The example provides a playable 6-row by 7-column game with human and computer-controlled players. Computer players use TreeForge's search, created with `create_search()`, with optional search enhancements that can be enabled globally or configured independently for each player.

## Requirements

- Python 3.11+
- TreeForge

## Installation

From the project root:

```bash
pip install -e .
pip install -e ./examples/connect_four
```

## Running

From the example directory:

```bash
python -m connect_four.main
```

By default, the game starts with two human players. Human players choose a column by entering its number, as shown above the board.

### Choosing Players

Each player can independently be a `human`, a `random` player, or a computer player that searches with `minimax` or `negamax`. The player type is the search algorithm, so there is no separate flag for it. The players are Red, who moves first, and Yellow.

```bash
python -m connect_four.main --red-player minimax --yellow-player human
```

Run two computer players against each other:

```bash
python -m connect_four.main --red-player minimax --yellow-player minimax
```

### Search Configuration

Every setting of TreeForge's `create_search()` can be set on the command line. The algorithm is the one setting that is the player type instead of a flag. The script passes the settings it is given to `create_search()` and leaves the checking to it, so a combination that does not fit together is reported by TreeForge and not by the script.

```bash
python -m connect_four.main --red-player minimax --yellow-player minimax --max-depth 4
```

A setting can be given for both players, or for one player by putting the player's name in front of the flag, as in `--red-max-depth` and `--yellow-max-depth`. A player's own setting overrides the global one. A setting that is not given has the default shown below. The defaults are the constants at the top of `main.py`, such as `DEFAULT_MAX_DEPTH`, and `main()` uses them for its parameters.

| Option | Description | Default |
|---|---|---|
| `--max-depth` | Maximum search depth, or `none` for no depth limit. | `4` |
| `--time-limit-seconds` | The time a search may take, in seconds. | No limit |
| `--node-limit` | The number of positions a search may visit. | No limit |
| `--alpha-beta` | Prune the search with alpha-beta. | Disabled |
| `--iterative-deepening` | Search to depth 1, 2, 3, and so on, and keep the result of the last completed iteration. Without a depth limit it needs a time or node limit. | Disabled |
| `--beam-width` | Search only this many moves in every position. This is faster, but the scores are no longer exact, and it cannot be combined with a transposition table. | Disabled |
| `--move-ordering` | Select a move-ordering strategy. | `none` |
| `--evaluator` | Use the Connect Four heuristic evaluator. | Disabled |
| `--use-canonicalization` | Treat a position and its horizontal mirror image as one. | Disabled |
| `--use-transposition-table` | Cache positions in a transposition table. | Disabled |
| `--dependency-tracking` | Track dependencies between positions in the transposition table. | Disabled |

A switch has no `--no-` form: it is off unless it is given. A player's switch, such as `--red-alpha-beta`, turns the setting on for that player only, so to use a setting for one player, give only that player's flag.

For example:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--red-max-depth 6 \
	--yellow-max-depth 4 \
	--red-alpha-beta \
	--yellow-move-ordering tactical
```

A full Connect Four game is too deep to search to the end, so the search depth matters much more than in smaller games. Without alpha-beta pruning, depths above about 6 become slow.

### Time and Node Limits

Instead of a fixed depth, a search can be limited by time or by the number of positions it visits. Combined with iterative deepening, it then returns the deepest result it finished:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player human \
	--max-depth none \
	--iterative-deepening \
	--time-limit-seconds 1 \
	--alpha-beta
```

### Evaluator

Without `--evaluator`, Minimax uses TreeForge's default evaluator, which only distinguishes wins, losses, and draws. A depth-limited search then sees every unfinished position as equal and can only react to forced results within its depth.

With `--evaluator`, positions are scored by `ConnectFourEvaluator`:

- Faster wins score higher and slower losses score higher.
- Unfinished positions are scored by counting open lines for each player, with a bonus for the center column.

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--evaluator \
	--alpha-beta
```

### Move Ordering

Three move-ordering strategies are provided:

| Strategy | Description |
|---|---|
| `none` | Use the game's original legal-move order. |
| `tactical` | Try immediate wins first, then moves that leave the opponent the fewest immediate winning replies. Ties prefer lower columns for Red and higher columns for Yellow. |
| `randomized` | Preserve tactical priorities while shuffling moves within each priority group. |
| `random` | Randomly shuffle all legal moves. |

Example:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--alpha-beta \
	--move-ordering tactical
```

Move ordering never changes the score Minimax finds, but it affects which of several equally good moves is chosen. The tactical strategy is what makes a player block a threat when every move would lose at the same search depth.

### Transposition Tables and Canonicalization

Transposition tables can reuse previously evaluated positions. Connect Four's canonicalizer recognizes a position and its horizontal mirror image as equivalent.

Enable both together:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--use-canonicalization \
	--use-transposition-table
```

Without `--use-canonicalization`, positions are identified by their exact board, even though the game's canonicalizer could recognize equivalent ones.

Dependency tracking can also be enabled when using a transposition table:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--use-canonicalization \
	--use-transposition-table \
	--dependency-tracking
```

### Warnings and Errors

`create_search()` decides which settings fit together, and the script prints what it says.

Canonicalization and dependency tracking both need a transposition table. If one of them is given without `--use-transposition-table`, TreeForge switches the table on and the script prints a warning before the game starts:

```text
warning: Red: --dependency-tracking calls for a transposition table, but --use-transposition-table is off; switching it on
```

Settings that cannot go together are errors. The script prints the error, with the player it is about, and exits with status 2 without playing:

```text
error: Red: Iterative deepening without a depth limit needs another limit, otherwise it never stops
```

The same goes for a value the search rejects, such as `--max-depth 0`, and for a beam search combined with any table setting. The settings of a player who does not search (`human` or `random`) are not used and are not checked.

### What Is Printed

Unless `--quiet` is given, every turn starts with its number and the player to move, with the player's type and piece, and then the board:

```text
Turn: 1
Current Player: Red (negamax) (RED)
```

The type is the player's search algorithm, so a `negamax` player is never labelled `minimax`. The last turn prints `Game Over` instead of a current player. Under the board, the game state shows the player to move and the number of moves played.

### Playing Multiple Games

Run a series of games between computer-controlled players:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--games 100
```

Search instances and their associated transposition tables are reused across games. Each game starts with a fresh board, while search-related cached information can persist.

At the end of a multi-game run, the program reports match results, aggregate search statistics, and final transposition-table sizes.

### Quiet Mode

Use `--quiet` to suppress boards and individual search results. Only the winner of each game is printed, followed by the aggregate statistics when more than one game is played.

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--games 100 \
	--quiet
```

### Move Delay

The delay between moves can be configured with `--delay`. The default is 0.5 seconds.

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--delay 0
```

### Comparing Search Configurations

One useful way to use this example is to give the two players different configurations and compare their results over many games. For example, a deeper search against a shallower one, both with the heuristic evaluator and a persistent transposition table:

```bash
python -m connect_four.main \
	--red-player minimax \
	--yellow-player minimax \
	--evaluator \
	--alpha-beta \
	--use-canonicalization \
	--use-transposition-table \
	--move-ordering randomized \
	--red-max-depth 5 \
	--yellow-max-depth 3 \
	--games 100 \
	--delay 0 \
	--quiet
```

This configuration creates an interesting experiment:

- **Different depths** show how much search depth matters, since the deeper player can see threats the shallower one cannot.
- **Randomized move ordering** keeps the tactical priorities but varies which equally ranked move is tried first, so the games are not all identical.
- **Persistent transposition tables** let each player reuse search information from previous games. The aggregate statistics show table hits and final table sizes.
- **Quiet mode and zero delay** keep the run fast and print only the winner of each game and the final summary.

Swapping the depths or move-ordering strategies between runs is a simple way to see how each setting affects the results and the search statistics.

## Features

### Game Implementation

- Standard 6-row by 7-column Connect Four board.
- Human, random, Minimax, and Negamax players.
- Column-based legal move generation.
- Gravity-based piece placement.
- Horizontal, vertical, and diagonal win detection.
- Draw detection when the board is full.
- Win, loss, and draw outcomes (valued by an `Evaluator`).
- Mutable game-state representation.
- Make/unmake move support with undo data.
- Position key generation for position identification.

### Search Capabilities

- TreeForge integration through `create_search()`, with Minimax or Negamax.
- Search depth, time, and node limits.
- Iterative deepening and beam search.
- Optional alpha-beta pruning.
- Configurable move ordering: tactical, randomized, or random.
- Heuristic position evaluation.
- Horizontal-reflection canonicalization.
- Transposition-table caching.
- Optional transposition-table dependency tracking.
- Every `create_search()` setting on the command line, with its warnings and errors reported by the script.
- Persistent search instances across multiple games.

### Search Statistics

Search results and aggregate match statistics include:

- Nodes visited.
- Leaf nodes.
- Terminal nodes.
- Alpha-beta cutoffs.
- Transposition-table hits.
- Transposition-table stores.
- Transposition-table invalidations and refreshes, when exposed by the search result.
- Search duration.
- Transposition-table sizes.

## Project Structure

```text
connect_four/
├── src/
│   └── connect_four/
│       ├── __init__.py
│       ├── main.py
│       ├── game.py
│       ├── evaluator.py
│       ├── canonicalizer.py
│       └── move_ordering.py
├── pyproject.toml
└── README.md
```

## Purpose

This example serves as both a reference implementation of TreeForge's `Game` interface and a demonstration of its search functionality.

It illustrates how a game can integrate with TreeForge's Minimax implementation and optionally extend search behavior through evaluators, canonicalizers, move ordering, alpha-beta pruning, and transposition tables.

It also provides a practical way to compare search configurations across multiple games and observe their effects through search statistics.
