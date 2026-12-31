"""Criação de modelos pelo nome."""

from collections.abc import Callable
from itertools import product
from typing import Any

from models.base import Recommender
from models.baselines import (
    PopularityRecommender,
    RandomRecommender,
    RecentPopularityRecommender,
)
from models.item_knn import ItemKNNRecommender
from models.matrix_factorization import ALSRecommender, BPRRecommender

MODELS: dict[str, Callable[..., Recommender]] = {
    "random": RandomRecommender,
    "popularity": PopularityRecommender,
    "recent_popularity": RecentPopularityRecommender,
    "item_knn": ItemKNNRecommender,
    "als": ALSRecommender,
    "bpr": BPRRecommender,
}
SEEDED_MODELS = {"random", "als", "bpr"}


def build_model(name: str, params: dict[str, Any], seed: int) -> Recommender:
    """Instancia um modelo.

    Parameters
    ----------
    name : str
        Chave de ``MODELS``.
    params : dict[str, Any]
        Hiperparâmetros.
    seed : int
        Semente dos modelos estocásticos.

    Returns
    -------
    Recommender
        Modelo não ajustado.

    Raises
    ------
    ValueError
        Se o nome for desconhecido.

    Examples
    --------
    >>> build_model("item_knn", {"n_neighbors": 20}, seed=42)
    """
    if name not in MODELS:
        raise ValueError(f"Modelo desconhecido: {name}")
    seeded = {"seed": seed} if name in SEEDED_MODELS else {}
    return MODELS[name](**params, **seeded)


def generate_param_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expande a grade em combinações; grade vazia gera uma combinação vazia.

    Parameters
    ----------
    grid : dict[str, list[Any]]
        Valores por hiperparâmetro.

    Returns
    -------
    list[dict[str, Any]]
        Produto cartesiano.

    Examples
    --------
    >>> generate_param_grid({"a": [1, 2]})
    [{'a': 1}, {'a': 2}]
    """
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]
