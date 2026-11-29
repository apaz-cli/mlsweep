"""Every reader of a sweep's METRIC agrees on which logged values count."""

from mlsweep._sweep import best_metric, metric_values


def test_bools_and_non_finite_values_are_not_metric_values():
    rows = [{"m": True}, {"m": float("nan")}, {"m": float("inf")}, {"m": "1"}, {"m": 3}, {"m": 0.5}, {}]
    assert metric_values(rows, "m") == [3.0, 0.5]
    assert best_metric([{"converged": True}], "converged", "maximize") is None

