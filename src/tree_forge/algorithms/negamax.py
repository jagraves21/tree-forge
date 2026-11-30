from __future__ import annotations

from collections.abc import Hashable
from math import inf, nextafter
from typing import TypeVar

from ._base import (
	_Node,
	_SearchContext,
	_TreeSearch,
	negated,
)
from ._table import _TableWriter


StateT = TypeVar("StateT")
MoveT = TypeVar("MoveT")
PlayerT = TypeVar("PlayerT")
UndoT = TypeVar("UndoT")


class Negamax(_TreeSearch[StateT, MoveT, PlayerT, UndoT]):
	"""Negamax search with optional alpha-beta pruning and caching.

	Negamax finds the same moves and scores as Minimax, and visits the
	same positions in the same order. The difference is how it keeps
	score: every position is valued from the perspective of the player
	who is to move there, and a move's value for that player is the
	opposite of its value for the opponent. The reported score is from
	the perspective of the player to move at the root, as for Minimax.

	Every position is valued by the evaluator, terminal ones included:
	the game only reports whether a position is terminal and what its
	outcome is, and the search never assigns values to wins, losses or
	draws itself. The evaluator is asked for the value of the position
	for the player to move there, and must be zero-sum, as Evaluator
	requires. Without an evaluator, a default Evaluator is used.

	Games in which the same player moves twice in a row are supported:
	whether a score has to be negated depends on the players of the two
	positions, not on the depth.

	With a canonicalizer, every searched position, including the root,
	is cached in a transposition table as an interval of possible
	values from the perspective of the player to move, which is how
	the table stores them. Cached information about a position is
	reused when it was gathered with at least the requested depth, or
	when it is proven (solved). The table must belong to a single game
	and evaluator. Cached scores are not adjusted for the ply or depth
	at which a position is reached, so an evaluator whose values depend
	on ply or depth may see stale values reused.

	When the table tracks dependencies, every position registers all
	of its legal continuations as dependencies, searched or not.
	Information discovered by later searches therefore improves the
	cached values of positions that were searched earlier, as
	described in TranspositionTable.

	Of several root moves that are equally good, the one that the move
	ordering ranks first is returned, whatever order they were searched
	in and whatever earlier searches cached. It never makes the search
	return a move with a worse score.

	Statistics that are not measured, such as cutoffs without
	alpha-beta pruning or table statistics without a table, are None.
	"""

	def _search_root(
		self,
		state: StateT,
		root_depth: int | None,
		context: _SearchContext,
	) -> _Node:
		"""Search the root position to the given depth."""
		counters = context.counters
		budget = context.budget
		limited = budget.limited

		table = self.transposition_table
		canonicalizer = self.canonicalizer
		tracking = table is not None and table.dependency_tracking

		writer = _TableWriter(table, counters)

		def evaluate_position(
			terminal: bool,
			player: PlayerT,
			ply: int,
			depth: int | None,
		) -> float:
			"""Return the evaluator's value of the current position.

			The value is from the perspective of the player to move. The
			search assigns no value of its own to any outcome.
			"""
			outcome = self.game.outcome(state, player) if terminal else None

			return self.evaluator.evaluate(
				state,
				player,
				outcome,
				ply,
				depth,
			)

		def negamax(
			depth: int | None,
			ply: int,
			alpha: float,
			beta: float,
			player: PlayerT,
			position=None,
		) -> _Node:
			"""Search a position.

			The score is from the perspective of the player to move,
			who is the given player. It is exact if it lies strictly
			between alpha and beta, and otherwise a bound. It is solved
			if it is proven independently of the depth limit.
			"""
			# A limit stops the search before another position is visited.
			if limited:
				budget.check(counters.nodes)

			counters.nodes += 1
			counters.max_ply = max(counters.max_ply, ply)

			cached_move = None

			# Look up the current position. Its canonical position is
			# reused if the caller already computed it.
			if table is not None:
				assert canonicalizer is not None

				if position is None:
					position = canonicalizer.canonicalize(state)

				entry = table.get(position.key)

				if entry is not None:
					counters.hits += 1

					if entry.best_move is not None:
						cached_move = position.from_canonical_move(
							entry.best_move
						)

					# The root is always searched, because a move is required.
					if ply > 0 and entry.is_usable_for_depth(depth):
						lower, upper = entry.lower, entry.upper

						if lower is not None and lower == upper:
							return _Node(lower, entry.solved, None)

						if self.alpha_beta:
							if lower is not None and lower >= beta:
								counters.cutoffs += 1

								return _Node(lower, False, None)

							if upper is not None and upper <= alpha:
								counters.cutoffs += 1

								return _Node(upper, False, None)

							if lower is not None:
								alpha = max(alpha, lower)

							if upper is not None:
								beta = min(beta, upper)

			# Bounds are classified against the window actually searched.
			window_alpha = alpha
			window_beta = beta

			terminal = self.game.is_terminal(state)

			# Handle terminal positions.
			if terminal:
				counters.leaves += 1
				counters.terminals += 1

				score = evaluate_position(True, player, ply, depth)

				writer.finish_leaf(position, depth, score, True)

				return _Node(score, True, None)

			# Handle depth-limited positions.
			if depth == 0:
				counters.leaves += 1
				score = evaluate_position(False, player, ply, depth)

				writer.finish_leaf(position, depth, score, False)

				return _Node(score, False, None)

			moves, pruned = self._select_moves(
				state,
				self.game.legal_moves(state),
				player,
			)

			# Handle positions without legal moves.
			if not moves:
				counters.leaves += 1
				score = evaluate_position(False, player, ply, depth)

				writer.finish_leaf(position, depth, score, False)

				return _Node(score, False, None)

			# Every move remembers its place in the move ordering, which
			# decides between equally good moves at the root.
			ranked = list(enumerate(moves))

			# Search the cached best move first when it is legal.
			if cached_move in moves:
				ranked.insert(0, ranked.pop(moves.index(cached_move)))

			# At the root, the best move of the previous iteration goes
			# first. This only changes the order of the search: the ranks
			# still decide between equally good moves.
			if ply == 0 and context.preferred_root_move is not None:
				for index, (_, move) in enumerate(ranked):
					if move == context.preferred_root_move:
						ranked.insert(0, ranked.pop(index))

						break

			best_score = -inf
			best_move = None
			# Moves that the beam dropped were not searched, so the
			# result cannot be proven.
			all_children_solved = not pruned
			cutoff_occurred = False
			continuations: dict[Hashable, int] = {}
			searched = 0

			next_depth = depth - 1 if depth is not None else None

			best_rank = 0

			for rank, move in ranked:
				undo_data = self.game.make_move(state, move)
				searched += 1

				try:
					# The child's score is from its own player's perspective.
					# It has to be negated unless that is the same player.
					child_player = self.game.current_player(state)
					same_player = child_player == player

					child_position = None

					if tracking:
						assert canonicalizer is not None

						child_position = canonicalizer.canonicalize(state)
						continuations[child_position.key] = (
							1 if same_player else -1
						)

					# At the root, a move that ranks above the best move so far
					# wins a tie, so it is searched for a score that equals the
					# best score instead of one that beats it.
					child_alpha = alpha

					if (
						ply == 0
						and self.alpha_beta
						and best_move is not None
						and rank < best_rank
					):
						child_alpha = nextafter(alpha, -inf)

					if same_player:
						child_window = (child_alpha, beta)
					else:
						child_window = (negated(beta), negated(child_alpha))

					child_score, child_solved, _ = negamax(
						next_depth,
						ply + 1,
						child_window[0],
						child_window[1],
						child_player,
						child_position,
					)
				finally:
					self.game.unmake_move(
						state,
						move,
						undo_data,
					)

				score = child_score if same_player else negated(child_score)

				if not child_solved:
					all_children_solved = False

				# At the root, equally good moves are decided by the move
				# ordering, no matter in which order they were searched. A
				# move found later is only preferred if it ranks higher.
				if (
					best_move is None
					or score > best_score
					or (ply == 0 and score == best_score and rank < best_rank)
				):
					best_move = move
					best_score = score
					best_rank = rank

				# Completed root moves are reported, so that an interrupted
				# search can still return the best of them.
				if ply == 0:
					if context.first_root_move is None:
						context.first_root_move = move

					context.best_move = best_move
					context.best_score = best_score

				if self.alpha_beta:
					alpha = max(alpha, best_score)

				if self.alpha_beta and alpha >= beta:
					# Only an infinite score closes the root's window. Moves
					# that rank above the best move so far must still be
					# searched, because they win a tie with it.
					if ply > 0 or all(
						later_rank > best_rank
						for later_rank, _ in ranked[searched:]
					):
						counters.cutoffs += 1
						cutoff_occurred = True
						break

			# The result also depends on the continuations that were not
			# searched: information about them may arrive from later
			# searches, so they are dependencies as well.
			if tracking and position is not None:
				assert canonicalizer is not None

				for _, move in ranked[searched:]:
					undo_data = self.game.make_move(state, move)

					try:
						child_position = canonicalizer.canonicalize(state)
						continuations[child_position.key] = (
							1
							if self.game.current_player(state) == player
							else -1
						)
					finally:
						self.game.unmake_move(
							state,
							move,
							undo_data,
						)

				continuations.pop(position.key, None)

			# A node is solved only when every legal continuation
			# was searched and every child was independently solved.
			solved = all_children_solved and not cutoff_occurred

			# Fully solved children establish an exact result regardless
			# of the alpha-beta window used to reach this node.
			if solved:
				lower, upper = best_score, best_score
			elif window_alpha > -inf and best_score <= window_alpha:
				lower, upper = None, best_score
			elif window_beta < inf and best_score >= window_beta:
				lower, upper = best_score, None
			else:
				lower, upper = best_score, best_score

			stored = writer.store(
				position,
				depth,
				lower,
				upper,
				best_move,
				solved,
			)

			# Dependencies describe the entry that is kept: if a deeper
			# result for this position was kept instead, its dependencies
			# stay as they are.
			if stored and tracking and position is not None:
				writer.replace_dependencies(position, continuations)

			return _Node(best_score, solved, best_move)

		return negamax(
			root_depth,
			0,
			-inf,
			inf,
			self.game.current_player(state),
		)
