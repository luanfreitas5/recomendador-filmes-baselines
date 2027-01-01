"""Matrizes esparsas usuário × item, indexadas apenas pelo treino."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse


@dataclass(frozen=True)
class InteractionData:
    """Visão do treino consumida pelos modelos.

    Attributes
    ----------
    matrix : sparse.csr_matrix
        Sinal de treino (positivos ou notas).
    seen : sparse.csr_matrix
        Tudo o que cada usuário já avaliou (mascarado no ranking).
    user_ids, item_ids : np.ndarray
        Identificadores originais, ordenados.
    train : pl.DataFrame
        Avaliações usadas no ajuste.
    """

    matrix: sparse.csr_matrix
    seen: sparse.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    train: pl.DataFrame

    @property
    def n_users(self) -> int:
        """Número de usuários indexados."""
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        """Número de itens presentes no treino."""
        return len(self.item_ids)

    def count_item_users(self) -> np.ndarray:
        """Conta quantos usuários têm cada item no sinal de treino."""
        return np.asarray(sparse.csr_matrix(self.matrix > 0).sum(axis=0)).ravel().astype(np.float64)


def map_to_index(values: np.ndarray, vocabulary: np.ndarray) -> np.ndarray:
    """Converte identificadores em posições do vocabulário; ausentes viram -1.

    Parameters
    ----------
    values : np.ndarray
        Identificadores a converter.
    vocabulary : np.ndarray
        Identificadores conhecidos, ordenados.

    Returns
    -------
    np.ndarray
        Índices inteiros.

    Examples
    --------
    >>> map_to_index(np.array([10, 7]), np.array([10, 20])).tolist()
    [0, -1]
    """
    if len(vocabulary) == 0:
        return np.full(len(values), -1)
    positions = np.clip(np.searchsorted(vocabulary, values), 0, len(vocabulary) - 1)
    return np.where(vocabulary[positions] == values, positions, -1)


def build_interaction_data(
    train: pl.DataFrame,
    train_mode: str,
    positive_threshold: float,
    extra_users: Sequence[int] | np.ndarray = (),
) -> InteractionData:
    """Monta as matrizes de treino.

    Parameters
    ----------
    train : pl.DataFrame
        Avaliações de ajuste.
    train_mode : str
        ``positive`` (nota >= limiar), ``all`` (toda interação) ou ``rating`` (nota como peso).
    positive_threshold : float
        Limiar de positivo.
    extra_users : Sequence[int] | np.ndarray, optional
        Usuários avaliados sem histórico (cold-start), by default ().

    Returns
    -------
    InteractionData
        Matrizes e vocabulários.

    Examples
    --------
    >>> data = build_interaction_data(train, "positive", 4.0)
    """
    users = train["user_id"].to_numpy()
    items = train["movie_id"].to_numpy()
    ratings = train["rating"].to_numpy()
    user_ids = np.union1d(users, np.asarray(extra_users, dtype=np.int64))
    item_ids = np.unique(items)
    rows, cols = map_to_index(users, user_ids), map_to_index(items, item_ids)
    shape = (len(user_ids), len(item_ids))

    keep = ratings >= positive_threshold if train_mode == "positive" else np.ones(len(train), bool)
    values = ratings if train_mode == "rating" else np.ones(len(train))
    matrix = sparse.csr_matrix(
        (values[keep].astype(np.float32), (rows[keep], cols[keep])), shape=shape
    )
    seen = sparse.csr_matrix((np.ones(len(train), np.float32), (rows, cols)), shape=shape)
    return InteractionData(matrix, seen, user_ids, item_ids, train)
