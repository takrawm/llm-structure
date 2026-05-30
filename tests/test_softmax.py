import math

import pytest

from transformer.softmax import softmax


def test_softmax_sums_to_one():
    result = softmax([1.0, 2.0, 3.0])
    assert math.isclose(sum(result), 1.0)


def test_softmax_largest_input_gets_highest_prob():
    result = softmax([1.0, 5.0, 2.0])
    assert result[1] == max(result)


def test_softmax_empty_raises():
    with pytest.raises(ValueError):
        softmax([])


def test_softmax_numerical_stability():
    large = [1000.0, 1001.0, 999.0]
    result = softmax(large)
    assert all(math.isfinite(p) for p in result)
    assert math.isclose(sum(result), 1.0)
