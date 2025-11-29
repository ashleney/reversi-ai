"""Optimize evaluation function coefficients using a genetic algorithm with multiprocessing."""

from __future__ import annotations

import itertools
import multiprocessing
import multiprocessing.pool
import os
import random
import typing

from board import create_initial_board
from player import MyPlayer

COEFF_SIZE = 5
CoeffType = tuple[float, float, float, float, float]


def play_game(player_a: MyPlayer, player_b: MyPlayer) -> int:
    """Return >0 if a wins against b, <0 if b wins against a, 0 for draw."""
    players = (player_a, player_b)

    current_player = 0
    board = create_initial_board(current_player)
    last_player_skipped = False

    while True:
        if board.tile_count[-1] > 16:
            max_depth = 3 if random.random() < 0.1 else 4
        else:
            max_depth = 5

        players[current_player].max_depth = max_depth
        players[current_player].use_opening_book = board.tile_count[-1] >= 50
        move = players[current_player].select_best_move(board)

        if move is not None:
            board = board.place(move, current_player)
            assert board
        else:
            if last_player_skipped:
                break
            last_player_skipped = True

        current_player = 1 if current_player == 0 else 0

    return board.get_end_score(0)


def play_game_with_coeffs(coeff_a: CoeffType, coeff_b: CoeffType) -> int:
    """Return 1 if a always wins against b, -1 if b always wins against a, 0 for draw."""
    game_a = play_game(
        MyPlayer(0, 1, time_limit=2, max_depth=5, eval_coeff=coeff_a),
        MyPlayer(1, 0, time_limit=2, max_depth=5, eval_coeff=coeff_b),
    )
    game_b = play_game(
        MyPlayer(0, 1, time_limit=2, max_depth=5, eval_coeff=coeff_b),
        MyPlayer(1, 0, time_limit=2, max_depth=5, eval_coeff=coeff_a),
    )
    return sign(sign(game_a) - sign(game_b))


def evaluate_coeffs(args: tuple[CoeffType, CoeffType]) -> int:
    """Play two games between players and return the result."""
    coeff_a, coeff_b = args
    result = play_game_with_coeffs(coeff_a, coeff_b)
    print(
        f"[{' '.join(f'{i:>7.2f}' for i in coeff_a)}]"
        f"  {'<' if result < 0 else '>' if result > 0 else '='}  "
        f"[{' '.join(f'{i:>7.2f}' for i in coeff_b)}]"
    )
    return result


def normalize_coeffs(coeffs: CoeffType) -> CoeffType:
    largest_abs = max(abs(i) for i in coeffs)
    new_coeffs = tuple(i / largest_abs * 100 for i in coeffs)
    return new_coeffs  # type: ignore


def random_coeffs() -> CoeffType:
    return normalize_coeffs(tuple(random.uniform(-1, 1) for _ in range(COEFF_SIZE)))  # type: ignore


def sign(n: float) -> typing.Literal[-1, 0, 1]:
    return -1 if n < 0 else 1 if n > 0 else 0


def evaluate_fitness(population: list[CoeffType], pool: multiprocessing.pool.Pool) -> dict[CoeffType, int]:
    """Evaluate fitness by having all individuals play against each other."""
    matches = list(itertools.combinations(population, r=2))
    results = pool.map(evaluate_coeffs, matches)

    fitness: dict[CoeffType, int] = {i: 0 for i in population}
    for (a, b), res in zip(matches, results):
        fitness[a] += res
        fitness[b] -= res

    fitness = dict(sorted(fitness.items(), key=lambda i: i[1], reverse=True))
    return fitness


def crossover(parent1: CoeffType, parent2: CoeffType) -> CoeffType:
    """Create offspring by combining two parents."""
    alpha = random.random()
    new_coeffs = tuple(alpha * c1 + (1 - alpha) * c2 for c1, c2 in zip(parent1, parent2))
    return normalize_coeffs(new_coeffs)  # type: ignore


def mutate(individual: CoeffType, mutation_scale: float = 0.2) -> CoeffType:
    """Mutate an individual's coefficients."""
    new_coeffs = [coeff + abs(coeff) * mutation_scale * random.gauss(-1, 1) for coeff in individual]
    return normalize_coeffs(new_coeffs)  # type: ignore


def select_parent(fitness: dict[CoeffType, int]) -> CoeffType:
    """Select a parent based on fitness."""
    min_fitness = min(fitness.values())
    (parent,) = random.choices(list(fitness.keys()), [i - min_fitness + 1 for i in fitness.values()])
    return parent


def optimize_coefficients(
    population_size: int = 20,
    generations: int = 20,
    initial_coeffs: list[CoeffType] | None = None,
) -> None:
    """Optimize coefficients using a "genetic" algorithm."""
    print(f"Starting optimization with {population_size} individuals, {generations} generations")

    if initial_coeffs:
        initial_coeffs = [normalize_coeffs(i) for i in initial_coeffs]
        population = initial_coeffs + [
            mutate(random.choice(initial_coeffs)) for _ in range(population_size - len(initial_coeffs))
        ]
    else:
        initial_coeffs = []
        population = [random_coeffs() for _ in range(population_size)]

    cpu_count = os.cpu_count()
    with multiprocessing.Pool(processes=cpu_count and cpu_count // 2) as pool:
        for generation in range(generations):
            print(f"Generation {generation + 1}/{generations}")

            fitness = evaluate_fitness(population, pool)

            for coeff, coeff_fitness in fitness.items():
                print(f"    {coeff_fitness:>2} {tuple(round(i) for i in coeff)}")
            print()

            population = initial_coeffs + [
                mutate(crossover(select_parent(fitness), select_parent(fitness)))
                for _ in range(population_size - len(initial_coeffs))
            ]


if __name__ == "__main__":
    initial_coeffs: list[CoeffType] = [
        # coeffs as they were progressively gotten from training
        (50, 30, 20, -5, -4),  # original
        (18, 100, 69, -62, -48),  # first training
        (8, 43, 72, -100, -47),  # more variance
        (5, 38, 84, -100, -40),  # shortened opening book, local minimum that gets beaten even by original
        (10, 13, 61, -100, -61),  # ensured to be able to beat all previous
        (60, 100, 52, -60, -60),  # outcome of testing
        (46, 100, 19, -62, -62),  # outcome of testing #2
        (7, 72, 42, -100, -58),  # outcome of testing #3
        (13, 100, 68, -83, -57),
    ]
    optimize_coefficients(initial_coeffs=initial_coeffs)
