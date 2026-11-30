import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import rmse  # noqa: E402


def test_worked_example_from_brief():
    # Ages 20, 35, 50 predicted as 22, 32, 54 -> squared errors 4, 9, 16 -> sqrt(29/3)
    assert rmse([20, 35, 50], [22, 32, 54]) == pytest.approx(math.sqrt(29 / 3))


def test_perfect_prediction_is_zero():
    assert rmse([4, 51, 103], [4, 51, 103]) == 0.0


def test_large_errors_dominate():
    # Same total absolute error (10), but one big miss gives a larger RMSE
    assert rmse([0] * 10, [10] + [0] * 9) > rmse([0] * 10, [1] * 10)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        rmse([1, 2], [1])
    with pytest.raises(ValueError):
        rmse([1, 2], [1, float("nan")])
    with pytest.raises(ValueError):
        rmse([], [])
