"""Baselines obrigatórios: aleatório e popularidade."""

import numpy as np
import polars as pl
from typing_extensions import Self

from data.interactions import InteractionData, map_to_index
from models.base import Recommender

SECONDS_PER_DAY = 86_400


class RandomRecommender(Recommender):
    """Escores aleatórios, determinísticos por usuário e independentes do lote."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.n_items = 0

    def fit(self, data: InteractionData) -> Self:
        """Guarda o tamanho do catálogo."""
        self.n_items = data.n_items
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Sorteia escores uniformes."""
        return np.stack(
            [np.random.default_rng([self.seed, int(u)]).random(self.n_items) for u in user_indices]
        )


class PopularityRecommender(Recommender):
    """Ordena os itens pelo número de usuários no treino."""

    def __init__(self) -> None:
        self.counts = np.empty(0)

    def fit(self, data: InteractionData) -> Self:
        """Conta usuários por item."""
        self.counts = data.count_item_users()
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Repete a contagem para cada usuário."""
        return np.tile(self.counts, (len(user_indices), 1))


class RecentPopularityRecommender(PopularityRecommender):
    """Popularidade restrita aos últimos ``window_days`` do treino."""

    def __init__(self, window_days: int = 90) -> None:
        super().__init__()
        self.window_days = window_days

    def fit(self, data: InteractionData) -> Self:
        """Conta avaliações dentro da janela."""
        start = int(data.train["timestamp"].to_numpy().max()) - self.window_days * SECONDS_PER_DAY
        recent = data.train.filter(pl.col("timestamp") >= start)
        columns = map_to_index(recent["movie_id"].to_numpy(), data.item_ids)
        self.counts = np.bincount(columns, minlength=data.n_items).astype(np.float64)
        return self
