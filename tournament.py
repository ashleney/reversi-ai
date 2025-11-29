"""Mock ELO tournament system for evaluating coefficients."""

import itertools
import multiprocessing
import random

import training


CoeffType = tuple[float, float, float, float, float]

STARTING_RATINGS: dict[CoeffType, float] = {
    (7, 90, 48, -100, -46): 1120,
    (7, 91, 47, -100, -45): 1116,
    (7, 90, 47, -100, -46): 1108,
    (14, 100, 47, -86, -78): 1104,
    (7, 90, 47, -100, -44): 1091,
    (7, 89, 47, -100, -47): 1082,
    (6, 90, 47, -100, -46): 1067,
    (8, 90, 47, -100, -46): 1059,
    (7, 90, 46, -100, -46): 1056,
    (11, 88, 50, -100, -56): 1032,
    (7, 79, 25, -100, -47): 1030,
    (8, 92, 49, -100, -50): 1026,
    (100, 60, 40, -10, -8): 1020,
    (10, 93, 46, -100, -54): 1020,
    (9, 95, 48, -100, -52): 1001,
    (18, 100, 69, -62, -48): 877,
    (7, 72, 42, -100, -58): 851,
    (60, 100, 52, -60, -60): 745,
}

K_FACTOR = 32


def expected_score(rating_a: float, rating_b: float) -> float:
    """Calculate expected score for player A against player B."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_elo(rating_a: float, rating_b: float, result: int) -> tuple[float, float]:
    """
    Update ELO ratings based on match result.
    result: 1 if A wins, -1 if B wins, 0 for draw
    """
    expected_a = expected_score(rating_a, rating_b)
    expected_b = 1 - expected_a

    # Convert result to score (1 for win, 0.5 for draw, 0 for loss)
    score_a = 1 if result > 0 else 0 if result < 0 else 0.5
    score_b = 1 - score_a

    new_rating_a = rating_a + K_FACTOR * (score_a - expected_a)
    new_rating_b = rating_b + K_FACTOR * (score_b - expected_b)

    return new_rating_a, new_rating_b


def run_tournament(rounds: int = 10, num_processes: int | None = None) -> dict[CoeffType, float]:
    """Run a round-robin ELO tournament with multiprocessing."""
    if num_processes is None:
        num_processes = multiprocessing.cpu_count()
        num_processes = num_processes and num_processes // 2

    ratings: dict[CoeffType, float] = STARTING_RATINGS

    print(f"Players: {len(ratings)}")
    print(f"Rounds: {rounds}")
    print(f"Starting ELO: {STARTING_RATINGS}")
    print(f"K-Factor: {K_FACTOR}")
    print(f"Processes: {num_processes}")
    print()

    for round_num in range(1, rounds + 1):
        print(f"\n--- Round {round_num} ---")

        matches = list(itertools.combinations(ratings.keys(), r=2))
        random.shuffle(matches)

        print(f"  Playing {len(matches)} matches in parallel...")
        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(training.evaluate_coeffs, matches)

        for (player_a, player_b), result in zip(matches, results):
            ratings[player_a], ratings[player_b] = update_elo(ratings[player_a], ratings[player_b], result)

        print(f"\n  Standings after Round {round_num}:")
        sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse=True)
        for rank, (coeff, rating) in enumerate(sorted_ratings, 1):
            print(f"    {rank}. {coeff} {rating:7.1f} ELO")

    return ratings


def print_final_results(ratings: dict[CoeffType, float]) -> None:
    """Print final tournament results."""
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'Rank':<6} {'ELO':<10} {'Coefficients'}")
    print("-" * 80)

    for rank, (coeffs, rating) in enumerate(sorted_ratings, 1):
        print(f"{rank:<6} {rating:<10.1f} {coeffs}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    final_ratings = run_tournament(rounds=5)
    print_final_results(final_ratings)
