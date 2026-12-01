# Tic-Tac-Toe

A Tic-Tac-Toe implementation demonstrating the TreeForge game interface and search capabilities.

The example provides a playable 3x3 game with human and computer-controlled players. Computer players use TreeForge's search, created with `create_search()`, with optional search enhancements that can be enabled globally or configured independently for each player.

## Requirements

- Python 3.11+
- TreeForge

## Installation

From the project root:

```bash
pip install -e .
pip install -e ./examples/tic_tac_toe
```

## Running

From the example directory:

```bash
python -m tic_tac_toe.main
```

By default, the game starts with two human players.

### Choosing Players

Each player can independently be a `human`, a `random` player, or a computer player that searches with `minimax` or `negamax`. The player type is the search algorithm, so there is no separate flag for it.

```bash
python -m tic_tac_toe.main --x-player minimax --o-player human --max-depth 9
```

Run two computer players against each other:

```bash
python -m tic_tac_toe.main --x-player minimax --o-player minimax --max-depth 9
```

### Search Configuration

Every setting of TreeForge's `create_search()` can be set on the command line. The algorithm is the one setting that is the player type instead of a flag. The script passes the settings it is given to `create_search()` and leaves the checking to it, so a combination that does not fit together is reported by TreeForge and not by the script.

```bash
python -m tic_tac_toe.main --x-player minimax --o-player minimax --max-depth 9
```

A setting can be given for both players, or for one player by putting the player's name in front of the flag, as in `--x-max-depth` and `--o-max-depth`. A player's own setting overrides the global one. A setting that is not given has the default shown below. The defaults are the constants at the top of `main.py`, such as `DEFAULT_MAX_DEPTH`, and `main()` uses them for its parameters.

| Option | Description | Default |
|---|---|---|
| `--max-depth` | Maximum search depth, or `none` for no depth limit. | `4` |
| `--time-limit-seconds` | The time a search may take, in seconds. | No limit |
| `--node-limit` | The number of positions a search may visit. | No limit |
| `--alpha-beta` | Prune the search with alpha-beta. | Disabled |
| `--iterative-deepening` | Search to depth 1, 2, 3, and so on, and keep the result of the last completed iteration. Without a depth limit it needs a time or node limit. | Disabled |
| `--beam-width` | Search only this many moves in every position. This is faster, but the scores are no longer exact, and it cannot be combined with a transposition table. | Disabled |
| `--move-ordering` | Select a move-ordering strategy. | `none` |
| `--evaluator` | Use the Tic-Tac-Toe heuristic evaluator. | Disabled |
| `--use-canonicalization` | Treat positions that are equivalent under board rotations and reflections as one. | Disabled |
| `--use-transposition-table` | Cache positions in a transposition table. | Disabled |
| `--dependency-tracking` | Track dependencies between positions in the transposition table. | Disabled |

A switch has no `--no-` form: it is off unless it is given. A player's switch, such as `--x-alpha-beta`, turns the setting on for that player only, so to use a setting for one player, give only that player's flag.

For example:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--x-max-depth 9 \
	--o-max-depth 5 \
	--x-alpha-beta \
	--o-move-ordering positional
```

### Time and Node Limits

Instead of a fixed depth, a search can be limited by time or by the number of positions it visits. Combined with iterative deepening, it then returns the deepest result it finished:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player human \
	--max-depth none \
	--iterative-deepening \
	--time-limit-seconds 1 \
	--alpha-beta
```

### Move Ordering

Three move-ordering strategies are provided:

| Strategy | Description |
|---|---|
| `none` | Use the game's original legal-move order. |
| `positional` | Prefer the center, then corners, then edges. |
| `randomized` | Preserve positional priorities while shuffling moves within each priority group. |
| `random` | Randomly shuffle all legal moves. |

Example:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--move-ordering positional
```

### Transposition Tables and Canonicalization

Transposition tables can reuse previously evaluated positions. Tic-Tac-Toe's canonicalizer recognizes equivalent board positions created by rotations and reflections.

Enable both together:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--use-canonicalization \
	--use-transposition-table
```

Without `--use-canonicalization`, positions are identified by their exact board, even though the game's canonicalizer could recognize equivalent ones.

Dependency tracking can also be enabled when using a transposition table:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--use-canonicalization \
	--use-transposition-table \
	--dependency-tracking
```

### Warnings and Errors

`create_search()` decides which settings fit together, and the script prints what it says.

Canonicalization and dependency tracking both need a transposition table. If one of them is given without `--use-transposition-table`, TreeForge switches the table on and the script prints a warning before the game starts:

```text
warning: X: --dependency-tracking calls for a transposition table, but --use-transposition-table is off; switching it on
```

Settings that cannot go together are errors. The script prints the error, with the player it is about, and exits with status 2 without playing:

```text
error: X: Iterative deepening without a depth limit needs another limit, otherwise it never stops
```

The same goes for a value the search rejects, such as `--max-depth 0`, and for a beam search combined with any table setting. The settings of a player who does not search (`human` or `random`) are not used and are not checked.

### What Is Printed

Unless `--quiet` is given, every turn starts with its number and the player to move, with the player's type and piece, and then the board:

```text
Turn: 1
Current Player: X (negamax) (X)
```

The type is the player's search algorithm, so a `negamax` player is never labelled `minimax`. The last turn prints `Game Over` instead of a current player. Under the board, the game state shows the player to move and the number of moves played.

### Playing Multiple Games

Run a series of games between computer-controlled players:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--games 100
```

Search instances and their associated transposition tables are reused across games. Each game starts with a fresh board, while search-related cached information can persist.

At the end of a multi-game run, the program reports match results, aggregate search statistics, and final transposition-table sizes.

### Quiet Mode

Use `--quiet` to suppress boards, individual search results, and aggregate statistics. Only the winner of each game is printed.

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--games 100 \
	--quiet
```

### Move Delay

The delay between moves can be configured with `--delay`. The default is 0.5 seconds.

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--max-depth 9 \
	--delay 0
```

### Watching the AIs Learn

One particularly interesting way to use this example is to run two Minimax players against each other with persistent transposition tables and dependency tracking:

```bash
python -m tic_tac_toe.main \
	--x-player minimax \
	--o-player minimax \
	--alpha-beta \
	--use-canonicalization \
	--use-transposition-table \
	--dependency-tracking \
	--move-ordering random \
	--max-depth 2 \
	--games 1000 \
	--delay 0 \
	--quiet
```

This configuration creates an interesting experiment:

- **Persistent transposition tables** allow each player to reuse search information from previous games.
- **Dependency tracking** helps maintain the validity of cached search information as positions are revisited.
- **Random move ordering** introduces variation in exploration, allowing the players to encounter different search paths.
- **Depth 2** keeps each individual search relatively shallow, making the accumulated knowledge from previous games especially interesting to observe.
- **Zero delay** allows games to run quickly.
- **Quiet mode** prints only the winner of each game, making the evolving match results easy to follow.

Initially, X and O may win games as they encounter positions they have not explored before. As their transposition tables accumulate useful information, more games may end in draws.

This is especially interesting in Tic-Tac-Toe because either player can force a draw with perfect play. The increasing frequency of draws provides a visible indication that the players are benefiting from information accumulated across games.

It is a simple way to experiment with persistent search knowledge and observe how caching, dependency tracking, and move ordering interact over repeated games.

## Features

### Game Implementation

- Standard 3x3 Tic-Tac-Toe rules.
- Human, random, Minimax, and Negamax players.
- A move count in the game state, shown as `Moves played`.
- Legal move generation.
- Terminal-state detection.
- Win, loss, and draw outcomes.
- Mutable game-state representation.
- Make/unmake move support with undo data.

### Search Capabilities

- TreeForge integration through `create_search()`, with Minimax or Negamax.
- Search depth, time, and node limits.
- Iterative deepening and beam search.
- Optional alpha-beta pruning.
- Configurable move ordering.
- Heuristic position evaluation.
- Board-symmetry canonicalization.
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
tic_tac_toe/
├── src/
│   └── tic_tac_toe/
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

