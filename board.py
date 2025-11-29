"""Representation of a reversi board together with basic board state evaluation."""

from __future__ import annotations

import collections
import functools
import random
import typing

# the static evaluation table used in the reversi program that was included with past versions of Microsoft Windows.
# secondary source: <https://samsoft.org.uk/reversi/strategy.htm#position>, an adaptation of pre-existing internet guides
# fmt: off
A1, B1, C1, D1, B2, C2, D2, C3, D3, D4 = (99, -8, 8, 6, -24, -4, -3, 7, 4, 0) 
WEIGHTS = [
    A1, B1, C1, D1, D1, C1, B1, A1,
    B1, B2, C2, D2, D2, C2, B2, B1,
    C1, C2, C3, D3, D3, C3, C2, C1,
    D1, D2, D3, D4, D4, D3, D2, D1,
    D1, D2, D3, D4, D4, D3, D2, D1,
    C1, C2, C3, D3, D3, C3, C2, C1,
    B1, B2, C2, D2, D2, C2, B2, B1,
    A1, B1, C1, D1, D1, C1, B1, A1,
]
# fmt: on

DIRECTIONS: list[tuple[int, int]] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
CORNER_DIRECTIONS = [
    ((0, 0), [(0, 1), (1, 0)]),
    ((0, 7), [(0, -1), (1, 0)]),
    ((7, 0), [(0, 1), (-1, 0)]),
    ((7, 7), [(0, -1), (-1, 0)]),
]

SYMBOLS = ("O", "I", " ")
ANSI_SYMBOLS = ("\033[34mO\033[0m", "\033[31mI\033[0m", "\033[90m-\033[0m")
ANSI_HIGHLIGHT = ("\033[44;97mO\033[0m", "\033[41;97mI\033[0m", "\033[47;90m-\033[0m")

FRONTIER_NEIGHBORS: typing.Sequence[typing.Sequence[int]] = []
for i in range(64):
    neighbors: list[int] = []
    y, x = i // 8, i % 8
    for dy, dx in DIRECTIONS:
        cy, cx = (y + dy), (x + dx)
        if 0 <= cy < 8 and 0 <= cx < 8:
            neighbors.append(cy * 8 + cx)
    FRONTIER_NEIGHBORS.append(neighbors)


class Board:
    """Representation of a Reversi board."""

    board: typing.Sequence[typing.Literal[0, 1, -1]]
    _hash: int

    def __init__(self, board: typing.Sequence[typing.Literal[0, 1, -1]]) -> None:
        self.board = tuple(board)
        self._hash = hash(self.board)

    @classmethod
    def from_raw_board(cls, raw_board: typing.Sequence[typing.Sequence[typing.Literal[0, 1, -1]]]) -> Board:
        return cls([i for row in raw_board for i in row])

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Board):
            return NotImplemented
        return self._hash == other._hash

    def __repr__(self) -> str:
        return f"<{type(self).__name__} '{''.join('ox-'[i] for i in self.board)}'>"

    def to_nested_list(self) -> list[list[typing.Literal[0, 1, -1]]]:
        """Convert the flat sequence board into a list."""
        return [[x for x in self.board[i : i + 8]] for i in range(0, 64, 8)]

    def human_repr(self, symbols: tuple[str, str, str] = SYMBOLS) -> str:
        """Create a human-readable string of the board."""
        return "\n".join(" ".join(symbols[tile] for tile in self.board[i : i + 8]) for i in range(0, 64, 8))

    def print_board(self, symbols: tuple[str, str, str] = ANSI_SYMBOLS) -> None:
        """Print the board with ansi colors."""
        print(self.human_repr(symbols))

    def print_board_with_move_highlight(self, pos: tuple[int, int]) -> None:
        """Print the board with ansi colors but highlight a tile."""
        print(
            "\n".join(
                " ".join(
                    ANSI_HIGHLIGHT[tile] if (i // 8, j) == pos else ANSI_SYMBOLS[tile]
                    for j, tile in enumerate(self.board[i : i + 8])
                )
                for i in range(0, 64, 8)
            )
        )

    def place(self, pos: tuple[int, int], player: typing.Literal[0, 1]) -> Board | None:
        """Return a new board with the stone placed, or None if illegal."""
        y, x = pos
        if self.board[y * 8 + x] != -1:
            return None

        board = list(self.board)
        board[y * 8 + x] = player

        flipped = False
        for dy, dx in DIRECTIONS:
            new_board = board.copy()
            new_board_differs = False
            for i in range(1, 8):
                cy, cx = y + dy * i, x + dx * i
                if not (0 <= cy < 8 and 0 <= cx < 8) or board[cy * 8 + cx] == -1:
                    break
                if board[cy * 8 + cx] == player:
                    board = new_board
                    if new_board_differs:
                        flipped = True
                    break
                new_board[cy * 8 + cx] = player
                new_board_differs = True

        if not flipped:
            return None

        return Board(board)

    def is_move_valid(self, pos: tuple[int, int], player: typing.Literal[0, 1]) -> bool:
        """Check whether a move is valid."""
        y, x = pos
        if self.board[y * 8 + x] != -1:
            return False

        for dy, dx in DIRECTIONS:
            new_board_differs = False
            cy, cx = y + dy, x + dx
            for i in range(1, 8):
                cy, cx = y + dy * i, x + dx * i
                if not (0 <= cy < 8 and 0 <= cx < 8) or self.board[cy * 8 + cx] == -1:
                    break
                if self.board[cy * 8 + cx] == player:
                    if new_board_differs:
                        return True
                    break
                new_board_differs = True

        return False

    def calculate_valid_moves(self, player: typing.Literal[0, 1]) -> list[tuple[tuple[int, int], Board]]:
        """Generate valid moves that can be played and their associated future boards."""
        boards: list[tuple[tuple[int, int], Board]] = []
        for x in range(8):
            for y in range(8):
                board = self.place((x, y), player)
                if board is not None:
                    boards.append(((x, y), board))

        return boards

    def valid_moves(self, player: typing.Literal[0, 1]) -> list[tuple[int, int]]:
        """Get all valid moves that can be played without creating new boards."""
        return [(x, y) for x in range(8) for y in range(8) if self.is_move_valid((x, y), player)]

    @functools.cached_property
    def tile_count(self) -> typing.Mapping[typing.Literal[0, 1, -1], int]:
        """The counts of tiles on the current board."""
        return collections.Counter(self.board)

    def get_end_score(self, player: typing.Literal[0, 1]) -> int:
        """Get the score given to players at the end of the game based on WOC rules."""
        other = 1 - player
        c = self.tile_count
        if c[player] > c[other]:
            return c[player] - c[other] + c[-1]
        elif c[other] > c[player]:
            return c[player] - c[other] - c[-1]
        else:
            return 0

    # all eval functions return [-1, 1]

    def position_eval(self, player: typing.Literal[0, 1], weights: typing.Sequence[int] = WEIGHTS) -> float:
        """Evaluate the board using a static positional weight table."""
        total = sum(weight if piece == player else -weight for weight, piece in zip(weights, self.board) if piece != -1)
        return total / sum(WEIGHTS)

    def corner_eval(self, player: typing.Literal[0, 1]) -> float:
        """Evaluate control of the four board corners."""
        occupied_corners = [self.board[pos] for pos in [0, 7, 58, 63] if self.board[pos] != -1]
        if not occupied_corners:
            return 0
        return sum(1 if piece == player else -1 for piece in occupied_corners) / len(occupied_corners)

    def mobility_eval(self, player: typing.Literal[0, 1]) -> float:
        """Evaluate the difference in number of legal moves. Very slow."""
        s, o = len(self.valid_moves(player)), len(self.valid_moves(1 - player))
        return (s - o) / (s + o + 1)

    def tile_difference_eval(self, player: typing.Literal[0, 1]) -> float:
        """Evaluate the raw tile difference between player and opponent."""
        other = 1 - player
        return (self.tile_count[player] - self.tile_count[other]) / (self.tile_count[player] + self.tile_count[other])

    def parity_eval(self) -> float:
        """Return parity evaluation based on number of empty squares. This is useless with minimax."""
        return 1 if self.tile_count[-1] % 2 == 0 else -1

    def frontier_eval(self, player: typing.Literal[0, 1]) -> float:
        """Evaluate frontier tiles, i.e. tiles with an empty tile next to them.."""
        # is slightly faster when bounds checking is precomputed
        frontier_self = 0
        frontier_opp = 0
        for i, neighbors in enumerate(FRONTIER_NEIGHBORS):
            if self.board[i] == -1:
                continue
            for j in neighbors:
                if self.board[j] == -1:
                    if self.board[i] == player:
                        frontier_self += 1
                    else:
                        frontier_opp += 1
                    break

        return (frontier_self - frontier_opp) / (frontier_self + frontier_opp + 1)

    def stability_eval(self, player: typing.Literal[0, 1]) -> float:
        """Evaluate the stability of pieces anchored by corners."""
        stability: list[set[int]] = [set(), set()]
        for (y, x), directions in CORNER_DIRECTIONS:
            tile = self.board[y * 8 + x]
            if tile == -1:
                continue

            stability[tile == player].add(y * 8 + x)
            for dy, dx in directions:
                for i in range(1, 7):
                    c = (y + dy * i) * 8 + (x + dx * i)
                    if self.board[c] != tile or c in stability[tile == player]:
                        break

                    stability[tile == player].add(c)

        my_stabilty = len(stability[1])
        opp_stability = len(stability[0])

        return (my_stabilty - opp_stability) / (my_stabilty + opp_stability + 1)


def create_initial_board(starting_player: typing.Literal[0, 1]) -> Board:
    """Create the standard initial reversi board."""
    other_player = 1 - starting_player
    board: list[list[typing.Literal[0, 1, -1]]] = [[-1 for _ in range(8)] for _ in range(8)]
    board[3][3] = other_player
    board[3][4] = starting_player
    board[4][3] = starting_player
    board[4][4] = other_player

    return Board.from_raw_board(board)


def create_random_board(expected_empties: int) -> Board:
    """Create a completely random board with some set amount of empties (not guaranteed)."""
    population = (0, 1, -1)
    weights = [(64 - expected_empties) // 2, (64 - expected_empties) // 2, expected_empties]
    return Board([random.choices(population, weights)[0] for _ in range(64)])
