"""Small utilities shared by the solvers."""

import math
from collections.abc import Iterable, Iterator


def split_midpoint(low: float, high: float) -> float:
    """Return a midpoint that preserves the split between ordered scores.

    With a strict `score > threshold` rule the lower endpoint is a valid threshold,
    but rounding up to the upper endpoint would move that sample to the wrong class.
    """
    # Use Python floats so adding NumPy scalars cannot overflow in their input dtype.
    left, right = float(low), float(high)
    midpoint = (left + right) / 2
    if math.isinf(midpoint):
        # Halve first only on overflow: doing it unconditionally can lose subnormals.
        midpoint = left / 2 + right / 2
    return midpoint if midpoint < high else left


def granularity_of_scores(scores: Iterable[float], number_of_decimal_places: int = 2) -> Iterator[float]:
    """Round scores down to a coarser granularity.

    Reduces a set of scores to the distinct candidate thresholds worth evaluating.
    Nothing in the package calls this today - grid search builds its candidates with
    `numpy.linspace` instead.

    Args:
        scores: the values to round.
        number_of_decimal_places: how many decimal places to keep.

    Yields:
        Each score rounded to `number_of_decimal_places`. Duplicates are not removed.
    """
    for score in scores:
        yield round(score, number_of_decimal_places)
