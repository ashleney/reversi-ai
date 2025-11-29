"""Small benchmarking runner for Reversi players."""

import argparse
import os
import random
import sys
import time
import typing

from board import Board, create_initial_board
from book import find_next_opening_move
from player import MyPlayer

parser = argparse.ArgumentParser()
parser.add_argument("--quiet")

args = parser.parse_args()


class RandomWeightedPlayer(MyPlayer):
    def select_best_move(self, board: Board, end_time: float | None = None) -> tuple[int, int] | None:
        """Choose a move based on board evaluation weighted by an eval."""
        moves = board.calculate_valid_moves(self.my_color)
        if not moves:
            return None

        if board.tile_count[-1] <= 10:
            return self.select_endgame_move(board)

        weights = [self.evaluate_board(future_board, self.my_color) for (_, future_board) in moves]
        offset = min(weights)
        ((move, _),) = random.choices(moves, weights=[weight - offset + 1 for weight in weights])
        return move


class GreedyPlayer(MyPlayer):
    def select_best_move(self, board: Board, end_time: float | None = None) -> tuple[int, int] | None:
        """Choose a move that maximizes the current tile count."""
        moves = board.calculate_valid_moves(self.my_color)
        if not moves:
            return None

        if move := find_next_opening_move(board, self.my_color):
            return move

        if board.tile_count[-1] <= 10:
            return self.select_endgame_move(board)

        move, _ = max(moves, key=lambda i: i[1].tile_difference_eval(self.my_color))
        return move


class SelfNewPlayer(MyPlayer):
    def select_best_move(self, board: Board, end_time: float | None = None) -> tuple[int, int] | None:
        self.use_opening_book = False
        return super().select_best_move(board, end_time)


players: dict[str, type[MyPlayer]] = {
    # "random": RandomWeightedPlayer,
    "new": SelfNewPlayer,
    # "greedy": GreedyPlayer,
    # "self": MyPlayer,
}


def clear_screen() -> None:
    """Clear the terminal screen."""
    return
    if sys.platform == "win32":
        os.system("cls")
    else:
        os.system("clear")


def evaluate_game(player_a: type[MyPlayer], player_b: type[MyPlayer]) -> int:
    """Evaluate a game between two players. Return how many more points player_a ended with."""
    current_player = 1 if random.random() < 0.5 else 0
    board = create_initial_board(current_player)
    last_player_skipped = False

    players = [player_a(0, 1), player_b(1, 0)]

    last_opening_empties = 60
    while True:
        # players[current_player].use_opening_book = board.tile_count[-1] >= 50
        start_time = time.time()
        move = players[current_player].select_best_move(board)
        end_time = time.time()

        old_board = board
        if move is not None:
            last_player_skipped = False
            if (board := board.place(move, 1 if current_player else 0)) is None:
                raise ValueError(f"Invalid move from {players[current_player]}: {move}, expected {old_board.valid_moves(typing.cast('typing.Literal[0, 1]', current_player))}")
        else:
            valid_moves = board.valid_moves(typing.cast("typing.Literal[0, 1]", current_player))
            if valid_moves:
                raise ValueError(f"Invalid move from {players[current_player]}: {move}, expected {valid_moves}")
            if last_player_skipped:
                break
            last_player_skipped = True

        if not args.quiet:
            if type(players[current_player]) is MyPlayer:
                clear_screen()
            print("".join("-" if tile == -1 else "*" if tile != current_player else "O" for tile in board.board) + " *")
            if move:
                board.print_board_with_move_highlight(move)
            else:
                board.print_board()
        if not args.quiet and type(players[current_player]) is MyPlayer:
            metadata = players[current_player].metadata
            if metadata.is_opening:
                last_opening_empties = board.tile_count[-1]

            print(
                f"empties {board.tile_count[-1]:<2} cache {len(players[0].possible_move_cache):<8} time {end_time - start_time:.2f} eval {metadata.eval:<9.2f} "
                f"depth {metadata.depth:<2} opening {last_opening_empties:<2} states: {metadata.states_searched:<5} "
                f"per-depth [{', '.join(f'{i:.2f}' for i in metadata.search_times)}] "
                + (f"abort {metadata.outoftime_error.call_time % 100:.3f} end {end_time % 100:.3f} " if metadata.outoftime_error else "")
            )

        if end_time - start_time > 1.0:
            print(f"\033[31mPlayer took too long ({end_time - start_time})\033[0m")
            time.sleep(10)

        current_player = not current_player

    if not args.quiet:
        print()
        clear_screen()
        board.print_board()
        print(f"eval {players[0].evaluate_board(board, 0):<9.2f} cache {len(players[0].possible_move_cache):<6} SCORE {board.get_end_score(0):<2} ")
        time.sleep(1)

    return board.get_end_score(0)


def evaluate_games(player_a: type[MyPlayer], player_b: type[MyPlayer]) -> None:
    """Evaluate multiple games between two players."""
    scores: list[int] = []
    for _ in range(PLAY_COUNT):
        scores.append(evaluate_game(player_a, player_b))

    win = sum(i > 0 for i in scores) / PLAY_COUNT
    loss = sum(i < 0 for i in scores) / PLAY_COUNT
    draw = sum(i == 0 for i in scores) / PLAY_COUNT
    avg = sum(scores) / PLAY_COUNT
    print(f"{player_name:8} : win:{win:.2%} loss:{loss:.2%} draw:{draw:.2%} avg:{avg:.0f}")


PLAY_COUNT = 10
for player_name, player in players.items():
    evaluate_games(MyPlayer, player)
