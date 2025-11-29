# Reversi Player
Basic reversi player with a 1MiB size constraint (python only).

## Background
Reversi is a solved game ([arXiv:2310.19387v3](https://arxiv.org/abs/2310.19387v3)), but reimplementing the full solution (edax with nbook) within the size limit is impossible. This player instead uses minimax with a simple heuristic combined with a small opening book.

## Code structure
```
board.py        - board representation of reversi including evaluation
book.py         - opening book reader
player.py       - reversi player with negamax and weighted evaluation

benchmark.py    - run a game against a modified player to test performance 
tournament.py   - run an elo-based tournament against other evaluation weights
training.py     - randomly select evaluation weights with a genetic algorithm

book.bytes.xz   - compressed opening book
```

## Strategy

Strategy is mostly drawn from [samsoft.org.uk/reversi/strategy.htm](https://samsoft.org.uk/reversi/strategy.htm).

### Evaluation

- **Early game** [60, 44] empties: Opening book lookup, 60-53 always uses book, 52-44 uses book only if positions are equal.
- **Mid game** [52, 11] empties: Heuristic evaluation (corners, mobility, frontier, positioning, tile difference) with negamax.
- **End game** [10, 1] empties: Brute-force search.

### Opening Book
The opening book is sourced from [orbanova.com/nbook](http://www.orbanova.com/nbook/) and compressed into a custom format of `[(u128 bitboard, u8 move), ...]`. Nbook covers positions with 60-32 empties, but the included book only covers positions with 60-44 empties.

States that nbook considers easily solvable by edax (even with more than 32 empties) are not included in nbook by default. Edax with depth 10 was used to ensure that all states with at least 60-53 empties have entries in our own custom book. (123522 positions from nbook plus 11687 for "trivial" boards)

The opening book is stored in `book.bytes.xz` using LZMA. LZMA was chosen because it's built-in to Python and provides sub-byte compression.
The nbook conversion code is excluded since it depends on ntest's and edax's source code.

## Heuristic Evaluation

The player uses iterative deepening negamax with a time limit constraint. Next board states and board evaluations are cached (since RAM is unrestricted). Python typically reaches depths of 3-5.

Evaluation functions are zero-sum and symmetric, and normalized to [-1, 1]. Weights were generated using a "genetic"-style training algorithm. The final chosen weights for mid-game are: 
- 7x occupied corner tiles
- 90x tile positions weighted by a simple table
- 48x stability (tiles anchored by our own corner)
- -100x frontier (tiles adjacent to empty spaces)
- -46x tile difference

> I personally find this result quite surprising. The ideal most and least significant evaluations turned out to differ from my previous assumptions.
> My original weights valued corner tiles as the most significant but they should actually be the least significant. They are implicitly calculated in position and stability, making the corner evaluation itself quite useless, if not misleading.
> Frontier turns out to be the most significant. I assume this is because it's effectively the only good indicator of advantage before any corners are taken, and helps prevents tile difference from letting ourselves get defeated early.
>
> Mobility evaluation got scrapped because it was too slow. It should better to evaluate the children states than to evaluate the parent with mobility.
> 
> This makes me think I should consider using different weights for different phases of the mid-game, but the training process is *very* slow, so this does not seem too viable.

## Possible improvements
- bitboards for faster board flipping (they offer a 5x speedup for finding child states but significantly slow down evaluation)
- different evaluation weights for different game phases (training is too slow)
- evaluation with pre-computed features like in edax (I do not quite understand what they are based on)
- bluffing by, for example, sacrificing a corner to get a guaranteed win (this would only work if we assume we can outsmart our opponent, in which case playing normally will probably yield better results)
- let the opening book only contain moves that disagree with the player evaluation to save space. (I believe this would be very computationally expensive)