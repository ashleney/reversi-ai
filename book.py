"""Opening book reader."""

import lzma
import pathlib
import struct
import typing
from typing import Literal

from board import Board

BOOK_PATH = pathlib.Path("book.bytes.xz")


SYMMETRIES: list[tuple[int, ...]] = []
for flip_xy in (False, True):
    for flip_x in (False, True):
        for flip_y in (False, True):
            sym = [0] * 64
            for i in range(64):
                y, x = i // 8, i % 8
                if flip_xy:
                    y, x = x, y
                if flip_x:
                    x = 7 - x
                if flip_y:
                    y = 7 - y
                sym[y * 8 + x] = i
            SYMMETRIES.append(tuple(sym))


def load_openings() -> dict[typing.Sequence[Literal[0, 1, -1]], int]:
    """Load raw openings, which are guaranteed to be symmetrical. The next player to play is always 0."""
    with open(BOOK_PATH, "rb") as f:
        raw_data = lzma.decompress(f.read())

    entry_size = struct.calcsize("<QQB")
    data: dict[typing.Sequence[Literal[0, 1, -1]], int] = {}
    for i in range(0, len(raw_data), entry_size):
        chunk = raw_data[i : i + entry_size]

        self_tiles, opp_tiles, next_move = struct.unpack("<QQB", chunk)
        board = tuple(
            0 if s == "1" else 1 if o == "1" else -1
            for s, o in zip(format(self_tiles, "064b"), format(opp_tiles, "064b"))
        )
        board = typing.cast("typing.Sequence[Literal[0, 1, -1]]", board)
        data[board] = next_move

    return data


OPENINGS = load_openings()


def find_next_opening_move(board: Board, player: Literal[0, 1]) -> tuple[int, int] | None:
    """Find the next move given a board and a player to play."""
    raw_board: list[Literal[0, 1, -1]] = [-1 if piece == -1 else 0 if piece == player else 1 for piece in board.board]
    for symmetry in SYMMETRIES:
        raw_board_symmetry: tuple[Literal[0, 1, -1], ...] = tuple(raw_board[i] for i in symmetry)
        if (move := OPENINGS.get(raw_board_symmetry)) is not None:
            move_symmetry = symmetry[move]
            return (move_symmetry // 8, move_symmetry % 8)

    return None


if __name__ == "__main__":
    for symmetry in SYMMETRIES:
        formatted = "\n".join(" ".join(f"{symmetry[y * 8 + x]:>2}" for x in range(8)) for y in range(8))
        print(formatted, end="\n\n")

    from board import create_initial_board

    i = 0
    missing: set[str] = set()

    def recursively_validate_book(board: Board, player: Literal[0, 1]) -> None:
        global i
        i += 1
        if i % 1000 == 0:
            print(f"testing {i:>6}/{len(OPENINGS)} missing {len(missing)}", end="\r")

        move = find_next_opening_move(board, player)

        raw_board = "".join("-" if tile == -1 else "*" if tile == player else "O" for tile in board.board)
        if move is None:
            for symmetry in SYMMETRIES:
                symmetrical_board = "".join(raw_board[i] for i in symmetry)
                if symmetrical_board in missing:
                    break
            else:
                missing.add(raw_board)
        else:
            valid_moves = board.valid_moves(player)
            if move not in valid_moves:
                raise ValueError(f"{move} not in {valid_moves} for {player} - {raw_board}")

        if board.tile_count[-1] >= 54:
            for _, next_board in board.calculate_valid_moves(player):
                recursively_validate_book(next_board, 1 if player == 0 else 0)

    initial_board = create_initial_board(0).place((2, 3), 0)
    assert initial_board
    recursively_validate_book(initial_board, 1)
    print()

    with open("missing.txt", "w") as file:
        file.write("\n".join(i + " *" for i in sorted(missing)) + "\n")
