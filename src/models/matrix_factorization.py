"""Fatoração de matrizes com ``implicit``: ALS e BPR.

``implicit >= 0.5`` recebe a matriz usuário × item. Passar a transposta treina
um modelo sem sentido, sem gerar erro.
"""

import numpy as np
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from implicit.nearest_neighbours import bm25_weight
from scipy import sparse
from threadpoolctl import threadpool_limits
from typing_extensions import Self

from data.interactions import InteractionData
from models.base import Recommender


class FactorizationRecommender(Recommender):
    """Base dos modelos de fatores latentes."""

    def __init__(self) -> None:
        self.user_factors = np.empty((0, 0))
        self.item_factors = np.empty((0, 0))

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Produto interno entre fatores de usuário e de item."""
        return self.user_factors[user_indices] @ self.item_factors.T


class ALSRecommender(FactorizationRecommender):
    """ALS implícito com confiança opcionalmente ponderada por BM25."""

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        alpha: float = 1.0,
        iterations: int = 15,
        weighting: str = "bm25",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.factors = factors
        self.regularization = regularization
        self.alpha = alpha
        self.iterations = iterations
        self.weighting = weighting
        self.seed = seed

    def fit(self, data: InteractionData) -> Self:
        """Treina o ALS (uma thread, para reprodutibilidade)."""
        confidence = data.matrix
        if self.weighting == "bm25":
            confidence = bm25_weight(confidence, K1=100, B=0.8).tocsr()
        model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.seed,
            num_threads=1,
        )
        with threadpool_limits(limits=1, user_api="blas"):
            model.fit((confidence * self.alpha).tocsr().astype(np.float32), show_progress=False)
        self.user_factors = np.asarray(model.user_factors)
        self.item_factors = np.asarray(model.item_factors)
        return self


class BPRRecommender(FactorizationRecommender):
    """Bayesian Personalized Ranking."""

    def __init__(
        self,
        factors: int = 64,
        learning_rate: float = 0.01,
        regularization: float = 0.01,
        iterations: int = 100,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed

    def fit(self, data: InteractionData) -> Self:
        """Treina o BPR rejeitando positivos na amostragem de negativos."""
        model = BayesianPersonalizedRanking(
            factors=self.factors,
            learning_rate=self.learning_rate,
            regularization=self.regularization,
            iterations=self.iterations,
            verify_negative_samples=True,
            random_state=self.seed,
            num_threads=1,
        )
        model.fit(sparse.csr_matrix(data.matrix > 0, dtype=np.float32), show_progress=False)
        self.user_factors = np.asarray(model.user_factors)
        self.item_factors = np.asarray(model.item_factors)
        return self
