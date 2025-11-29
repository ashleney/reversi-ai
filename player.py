"""Simple reversi AI compliant with the assigned protocol."""

from __future__ import annotations

import dataclasses
import sys
import time
import typing

from board import Board
from book import find_next_opening_move


class OutOfTimeError(Exception):
    """Raised when the player ran out of time and has to return a decision right now."""

    call_time: float
    """When the error was created."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        self.call_time = time.time()


@dataclasses.dataclass
class MoveMetadata:
    """Metadata regarding the last made move."""

    eval: float = 0
    """Expected score reached by the given minimax algorithm."""
    depth: int = 0
    """The depth reached by the algorithm in a given time-limit."""
    is_opening: bool = False
    """Whether the move was gotten from the opening book."""
    states_searched: int = 0
    """How many states were evaluated."""
    search_times: list[float] = dataclasses.field(default_factory=list[float])
    """Time spent searching until per depth."""
    outoftime_error: OutOfTimeError | None = None
    """Error that triggered the end of search."""
    outoftime_checks: list[tuple[float, str]] = dataclasses.field(default_factory=list[tuple[float, str]])
    """Times of checks performed when guarding against outoftime."""
    expected_end_time: float | None = None
    """Expected end time for outoftime checks."""


class MyPlayer:
    """early-game 0.8MiB opening book, mid-game 4-depth negamax, end-game greedy search"""

    my_color: typing.Literal[0, 1]
    """The player id of self."""
    opponent_color: typing.Literal[0, 1]
    """The player id of opponent."""
    possible_move_cache: dict[tuple[Board, typing.Literal[0, 1]], list[tuple[tuple[int, int], Board]]]
    """Cached mapping of (board, player_to_move) to [(position, future_board), ...]."""
    evaluation_cache: dict[tuple[Board, typing.Literal[0, 1]], float]
    """Cached mapping of (board, player) to evaluation."""
    time_limit: float | None
    """Time limit for selecting a move."""
    max_depth: int | None
    """Maximum depth allowed for negamax search. Does not apply to endgame."""
    eval_coeff: typing.Sequence[float]
    """Eval coefficients used in negamax search. Default is refined in training."""
    use_opening_book: bool
    """Whether an opening book is allowed to be used."""

    def __init__(
        self,
        my_color: typing.Literal[0, 1],
        opponent_color: typing.Literal[0, 1],
        /,
        *,
        time_limit: float | None = 0.8,
        max_depth: int | None = None,
        eval_coeff: typing.Sequence[float] = (7, 90, 48, -100, -46),  # coeffs decided in training.py
        use_opening_book: bool = True,
    ) -> None:
        self.my_color = my_color
        self.opponent_color = opponent_color
        self.possible_move_cache = {}
        self.evaluation_cache = {}
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.eval_coeff = eval_coeff
        self.use_opening_book = use_opening_book
        self.metadata = MoveMetadata()

    def clean_cache(self, new_board: Board) -> None:
        """Clean some obviously unreachable states from cache."""
        for board, player in list(self.possible_move_cache.keys()):
            if board.tile_count[-1] > new_board.tile_count[-1]:
                del self.possible_move_cache[(board, player)]

    def calculate_valid_moves_with_cache(
        self, board: Board, player: typing.Literal[0, 1]
    ) -> list[tuple[tuple[int, int], Board]]:
        """Calculate valid moves for a board, using the cache by default."""
        if (moves := self.possible_move_cache.get((board, player))) is not None:
            return moves

        moves = self.possible_move_cache[(board, player)] = board.calculate_valid_moves(player)
        return moves

    def calculate_valid_moves_with_cache_and_pass(
        self, board: Board, player: typing.Literal[0, 1]
    ) -> list[tuple[tuple[int, int], Board]] | list[tuple[None, Board]]:
        """Calculate valid moves for a board, if no move is valid then return None."""
        moves = self.calculate_valid_moves_with_cache(board, player)
        return moves or [(None, board)]

    def evaluate_board(self, board: Board, player: typing.Literal[0, 1]) -> float:
        """Evaluate a board in favor of a player."""
        # weights are only applicable for the midgame [52, 11] empties
        # earlygame uses an opening book and endgame uses greedy search
        # negamax at 11 empties can manage to search states up to 2 empties, in which case tile difference shouldn't matter
        return (
            self.eval_coeff[0] * board.corner_eval(player)
            + self.eval_coeff[1] * board.position_eval(player)
            + self.eval_coeff[2] * board.stability_eval(player)
            + self.eval_coeff[3] * board.frontier_eval(player)
            + (self.eval_coeff[4] if board.tile_count[-1] > 5 else 0) * board.tile_difference_eval(player)
        )

    def evaluate_board_with_cache(self, board: Board, player: typing.Literal[0, 1]) -> float:
        """Evaluate a board in favor of a player, using the cache by default."""
        if (eval := self.evaluation_cache.get((board, player))) is not None:
            return eval
        if (eval := self.evaluation_cache.get((board, 1 - player))) is not None:
            return -eval

        eval = self.evaluation_cache[(board, player)] = self.evaluate_board(board, player)
        return eval

    def check_timeout(self, end_time: float | None) -> None:
        """Check whether OutOfTimeError should be raised. Logs a check attempt."""
        if end_time is None:
            return

        current_time = time.time()
        frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
        message = f"{frame.f_globals['__file__']}:{frame.f_lineno}"
        self.metadata.outoftime_checks = [*self.metadata.outoftime_checks[-3:], (current_time, message)]
        if current_time > end_time:
            raise OutOfTimeError()

    def negamax_evaluate(
        self,
        board: Board,
        player: typing.Literal[0, 1],
        depth: int,
        alpha: float = -float("inf"),
        beta: float = float("inf"),
        abort_next_pass: bool = False,
        end_time: float | None = None,
    ) -> float:
        """Recursively evaluate the current board in favor of a given player.

        Prefers to search more promising boards first.
        If end_time is given, then abort early if time is exceeded.
        """
        self.check_timeout(end_time)
        if board.tile_count[-1] == 0 or board.tile_count[0] == 0 or board.tile_count[1] == 0:
            return 10000 * board.get_end_score(player)
        if depth == 0:
            eval = self.evaluate_board_with_cache(board, player)
            return eval

        other = 1 - player

        evals = [
            (move, future_board, self.evaluate_board_with_cache(future_board, player))
            for move, future_board in self.calculate_valid_moves_with_cache_and_pass(board, player)
        ]
        evals.sort(key=lambda i: i[2], reverse=True)

        max_eval = -float("inf")
        for move, future_board, _ in evals:
            self.metadata.states_searched += 1
            if move is None and abort_next_pass:
                return 10000 * board.get_end_score(player)

            score = -self.negamax_evaluate(
                future_board,
                other,
                depth - 1 if move is not None else depth,
                -beta,
                -alpha,
                abort_next_pass=move is None,
                end_time=end_time,
            )
            self.check_timeout(end_time)

            max_eval = max(max_eval, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        return max_eval

    def negamax_endgame_evaluate(
        self,
        board: Board,
        player: typing.Literal[0, 1],
        alpha: int = -65,
        beta: int = 65,
        abort_next_pass: bool = False,
    ) -> int:
        """Recursively search to the end of the game to determine if player can force a win."""
        if board.tile_count[-1] == 0 or board.tile_count[0] == 0 or board.tile_count[1] == 0:
            return board.get_end_score(player)

        other = 1 - player

        moves = self.calculate_valid_moves_with_cache_and_pass(board, player)

        max_score = -65
        for move, future_board in moves:
            self.metadata.states_searched += 1
            if move is None and abort_next_pass:
                return board.get_end_score(player)

            score = -self.negamax_endgame_evaluate(
                future_board,
                other,
                alpha=-beta,
                beta=-alpha,
                abort_next_pass=move is None,
            )
            max_score = max(max_score, score)
            alpha = max(alpha, max_score)
            if alpha >= beta:
                break

        return max_score

    def select_midgame_move(self, board: Board, end_time: float | None = None) -> tuple[int, int] | None:
        """Select the best midgame move using negamax with heuristic eval."""
        moves = self.calculate_valid_moves_with_cache(board, self.my_color)
        if not moves:
            return None

        best_move = None
        for depth in range(1, self.max_depth or board.tile_count[-1]):
            depth_start_time = time.time()
            try:
                evals = [
                    (
                        -self.negamax_evaluate(future_board, self.opponent_color, depth=depth, end_time=end_time),
                        (move, future_board),
                    )
                    for move, future_board in moves
                ]
                best_eval, (best_move, _) = max(evals)
                self.metadata.eval = best_eval
                self.metadata.depth = depth
            except OutOfTimeError as e:
                self.metadata.outoftime_error = e

            depth_search_time = time.time() - depth_start_time
            self.metadata.search_times.append(depth_search_time)
            if self.metadata.outoftime_error:
                break
            if end_time and end_time - time.time() < depth_search_time * 4:
                break  # average amount of moves per depth is about 9.5, so we should expect (9.5)^depth searches

        if best_move is None:
            return moves[0][0]  # we ran out of time before even finishing the first depth, pick any valid move

        return best_move

    def select_endgame_move(self, board: Board) -> tuple[int, int] | None:
        """Select the best endgame move using greedy search."""
        moves = self.calculate_valid_moves_with_cache(board, self.my_color)
        if not moves:
            return None

        evals: list[tuple[int, tuple[int, int]]] = []
        for move, future_board in moves:
            eval = -self.negamax_endgame_evaluate(future_board, self.opponent_color)
            evals.append((eval, move))
            if eval > 0:
                break # if we found a winning move, play it right away

        eval, move = max(evals)
        self.metadata.eval = 10000 * eval
        return move

    def select_best_move(self, board: Board, end_time: float | None = None) -> tuple[int, int] | None:
        """Select the best move using greedy minimax evaluation.

        Searches in increasing depth until time limit is reached.
        """
        self.metadata = MoveMetadata()
        self.metadata.expected_end_time = end_time = end_time or (self.time_limit and time.time() + self.time_limit)

        if self.use_opening_book and (move := find_next_opening_move(board, self.my_color)) is not None:
            self.metadata.is_opening = True
            return move
        elif board.tile_count[-1] <= 10:
            return self.select_endgame_move(board)
        else:
            return self.select_midgame_move(board, end_time=end_time)

    def select_move(
        self, raw_board: typing.Sequence[typing.Sequence[typing.Literal[0, 1, -1]]]
    ) -> tuple[int, int] | None:
        """Select a move given the raw (nested) board representation."""
        end_time = self.time_limit and time.time() + self.time_limit
        board = Board.from_raw_board(raw_board)
        self.clean_cache(board)
        move = self.select_best_move(board, end_time=end_time)
        return move


assert MyPlayer.__doc__ and len(MyPlayer.__doc__) <= 80
