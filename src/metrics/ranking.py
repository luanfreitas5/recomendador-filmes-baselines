"""Métricas de ranking por usuário, com relevância binária."""

import numpy as np


def compute_ranking_metrics(hits: np.ndarray, n_relevant: np.ndarray, k: int) -> dict:
    """Calcula Recall@k, NDCG@k e AP@k de cada usuário.

    O denominador é ``min(k, n_relevant)``, para que 1,0 seja sempre alcançável.
    Itens relevantes ausentes do treino contam em ``n_relevant`` (são erros).

    Parameters
    ----------
    hits : np.ndarray
        Booleana ``(n_users, k_max)``: a posição acertou?
    n_relevant : np.ndarray
        Total de relevantes por usuário (> 0).
    k : int
        Tamanho da lista.

    Returns
    -------
    dict
        ``recall``, ``ndcg`` e ``map``, cada um um vetor por usuário.

    Raises
    ------
    ValueError
        Se algum usuário não tiver itens relevantes.

    Examples
    --------
    >>> compute_ranking_metrics(np.array([[True, False]]), np.array([1]), 2)["recall"]
    array([1.])
    """
    if (n_relevant <= 0).any():
        raise ValueError("Todo usuário avaliado precisa de ao menos um item relevante.")
    top = hits[:, :k].astype(np.float64)
    ranks = np.arange(1, top.shape[1] + 1)
    discounts = 1.0 / np.log2(ranks + 1)
    ideal = np.minimum(n_relevant, k)
    ideal_dcg = np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))[ideal - 1]
    precision_at_rank = np.cumsum(top, axis=1) / ranks
    return {
        "recall": top.sum(axis=1) / ideal,
        "ndcg": top @ discounts / ideal_dcg,
        "map": (precision_at_rank * top).sum(axis=1) / ideal,
    }
