"""Item-kNN: cosseno com encolhimento e top-k vizinhos."""

import numpy as np
from scipy import sparse
from typing_extensions import Self

from data.interactions import InteractionData
from models.base import Recommender


def compute_item_similarity(
    matrix: sparse.csr_matrix, n_neighbors: int, shrinkage: float
) -> sparse.csr_matrix:
    """Calcula similaridade item-item ``cosseno * co / (co + shrinkage)``.

    Parameters
    ----------
    matrix : sparse.csr_matrix
        Matriz binária usuário × item.
    n_neighbors : int
        Vizinhos mantidos por item.
    shrinkage : float
        Penaliza pares com poucas coocorrências.

    Returns
    -------
    sparse.csr_matrix
        Linha ``i`` contém os vizinhos do item ``i``.

    Examples
    --------
    >>> compute_item_similarity(matrix, n_neighbors=50, shrinkage=10.0)
    """
    cooccurrence = (matrix.T @ matrix).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel())
    pairs = cooccurrence.tocoo()
    values = pairs.data / (norms[pairs.row] * norms[pairs.col])
    values *= pairs.data / (pairs.data + shrinkage)
    similarity = sparse.csr_matrix((values, (pairs.row, pairs.col)), shape=cooccurrence.shape)

    indptr = np.asarray(similarity.indptr)
    for row in range(len(indptr) - 1):
        low, high = indptr[row], indptr[row + 1]
        if high - low > n_neighbors:
            drop = np.argsort(-similarity.data[low:high], kind="stable")[n_neighbors:]
            similarity.data[low + drop] = 0
    similarity.eliminate_zeros()
    return similarity


class ItemKNNRecommender(Recommender):
    """Soma as similaridades dos itens do histórico do usuário."""

    def __init__(self, n_neighbors: int = 50, shrinkage: float = 10.0) -> None:
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.history = sparse.csr_matrix((0, 0))
        self.similarity = sparse.csr_matrix((0, 0))

    def fit(self, data: InteractionData) -> Self:
        """Calcula a vizinhança a partir do sinal binarizado."""
        self.history = sparse.csr_matrix(data.matrix > 0, dtype=np.float64)
        self.similarity = compute_item_similarity(self.history, self.n_neighbors, self.shrinkage)
        return self

    def score(self, user_indices: np.ndarray) -> np.ndarray:
        """Multiplica o histórico pela similaridade."""
        return (self.history[user_indices] @ self.similarity).toarray()
