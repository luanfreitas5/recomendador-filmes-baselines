"""Interface comum dos recomendadores."""

from abc import ABC, abstractmethod

import numpy as np
from typing_extensions import Self

from data.interactions import InteractionData


class Recommender(ABC):
    """Modelo que pontua todos os itens do treino para um lote de usuários."""

    @abstractmethod
    def fit(self, data: InteractionData) -> Self:
        """Ajusta o modelo.

        Parameters
        ----------
        data : InteractionData
            Visão do treino.

        Returns
        -------
        Self
            O próprio modelo.
        """

    @abstractmethod
    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Calcula escores.

        Parameters
        ----------
        user_indices : np.ndarray
            Linhas da matriz de treino.

        Returns
        -------
        np.ndarray
            Matriz ``(len(user_indices), n_items)``; maior é melhor.
        """
