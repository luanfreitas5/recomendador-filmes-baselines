import numpy as np
import polars as pl
import pytest

from data.interactions import InteractionData, build_interaction_data
from evaluation.cold_start import sample_cold_users, truncate_user_history
from evaluation.evaluator import build_evaluation_set, recommend_top_k
from models.factory import build_model, generate_param_grid


@pytest.fixture(scope="module")
def data(ratings: pl.DataFrame) -> InteractionData:
    return build_interaction_data(ratings, "positive", 4.0, extra_users=[999])


@pytest.mark.parametrize(
    "name", ["random", "popularity", "recent_popularity", "item_knn", "als", "bpr"]
)
def test_model_scores_shape_and_determinism(name: str, data: InteractionData):
    users = np.array([0, 1, 2])
    first = build_model(name, {}, seed=42).fit(data).score(users)
    second = build_model(name, {}, seed=42).fit(data).score(users)
    assert first.shape == (3, data.n_items)
    np.testing.assert_allclose(first, second)


def test_item_knn_recommends_the_preferred_genre(data: InteractionData):
    """Comportamental: o usuário 2 só gosta da primeira metade do catálogo."""
    model = build_model("item_knn", {}, seed=42).fit(data)
    popularity = build_model("popularity", {}, seed=42).fit(data)
    user = np.flatnonzero(data.user_ids == 2)
    top = recommend_top_k(model, popularity, data, user, k=1)
    assert (data.item_ids[top] <= 15).all()


def test_seen_items_are_masked_and_cold_user_gets_popularity(data: InteractionData):
    model = build_model("als", {"factors": 4, "iterations": 2}, seed=42).fit(data)
    popularity = build_model("popularity", {}, seed=42).fit(data)
    top = recommend_top_k(model, popularity, data, np.array([0]), k=5)
    assert not set(top[0]) & set(data.seen[0].indices)
    cold = np.flatnonzero(data.user_ids == 999)
    np.testing.assert_array_equal(
        recommend_top_k(model, popularity, data, cold, k=5),
        recommend_top_k(popularity, popularity, data, cold, k=5),
    )


def test_evaluation_set_counts_cold_items_as_relevant(data: InteractionData):
    heldout = pl.DataFrame({"user_id": [1, 1], "movie_id": [1, 500], "rating": [5.0, 5.0]})
    eval_set = build_evaluation_set(data, heldout, 4.0)
    assert eval_set.n_relevant.tolist() == [2]
    assert len(eval_set.relevant[0]) == 1
    with pytest.raises(ValueError, match="relevante"):
        build_evaluation_set(data, heldout, 6.0)


def test_truncation_only_affects_cohort(ratings: pl.DataFrame):
    truncated = truncate_user_history(ratings, np.array([1]), 3)
    assert truncated.filter(pl.col("user_id") == 1).height == 3
    assert truncated.filter(pl.col("user_id") == 2).height == 20
    with pytest.raises(ValueError, match="elegíveis"):
        sample_cold_users(ratings, ratings, 100, 0.5, 42)


def test_factory():
    assert generate_param_grid({}) == [{}]
    with pytest.raises(ValueError, match="desconhecido"):
        build_model("xyz", {}, seed=1)
