import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from metrics.beyond_accuracy import (
    compute_coverage,
    compute_diversity,
    compute_novelty,
    compute_tail_share,
)
from metrics.confidence import compare_paired_bootstrap, compute_bootstrap_interval
from metrics.ranking import compute_ranking_metrics

pytestmark = pytest.mark.smoke


def test_ranking_metrics_known_case():
    result = compute_ranking_metrics(np.array([[False, True, False]]), np.array([2]), 3)
    assert result["recall"][0] == pytest.approx(0.5)
    assert result["map"][0] == pytest.approx(0.25)
    assert result["ndcg"][0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


@given(st.lists(st.booleans(), min_size=5, max_size=5))
def test_ranking_metrics_are_bounded(hits: list[bool]):
    result = compute_ranking_metrics(np.array([hits]), np.array([max(1, sum(hits))]), 5)
    assert all(0 <= values[0] <= 1 + 1e-9 for values in result.values())


def test_ranking_requires_relevant_items():
    with pytest.raises(ValueError, match="relevante"):
        compute_ranking_metrics(np.array([[False]]), np.array([0]), 1)


def test_beyond_accuracy():
    top = np.array([[0, 1]])
    counts = np.array([8.0, 1.0, 1.0, 1.0, 1.0])
    assert compute_coverage(top, 5) == pytest.approx(0.4)
    assert compute_tail_share(top, counts)[0] == pytest.approx(0.5)
    assert compute_novelty(top, counts, 8)[0] == pytest.approx(1.5)
    genres = np.array([[1, 0], [1, 0]])
    assert compute_diversity(top, genres)[0] == 0.0
    assert compute_diversity(np.array([[0]]), genres)[0] == 0.0


def test_bootstrap_contains_mean():
    interval = compute_bootstrap_interval(np.linspace(0, 1, 50), n_boot=200)
    assert interval.low <= interval.mean <= interval.high


def test_bootstrap_errors():
    with pytest.raises(ValueError, match="bootstrap"):
        compute_bootstrap_interval(np.array([]))
    with pytest.raises(ValueError, match="pareada"):
        compare_paired_bootstrap(np.array([1.0]), np.array([1.0, 2.0]))
