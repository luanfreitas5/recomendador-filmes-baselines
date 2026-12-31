"""Métricas além da acurácia."""

import numpy as np

HEAD_FRACTION = 0.2


def compute_coverage(top_items: np.ndarray, n_items: int) -> float:
    """Fração do catálogo que aparece em alguma lista.

    Parameters
    ----------
    top_items : np.ndarray
        Índices recomendados ``(n_users, k)``.
    n_items : int
        Tamanho do catálogo.

    Returns
    -------
    float
        Valor entre 0 e 1.

    Examples
    --------
    >>> compute_coverage(np.array([[0, 1], [1, 2]]), 6)
    0.5
    """
    return len(np.unique(top_items)) / n_items


def compute_novelty(top_items: np.ndarray, item_counts: np.ndarray, n_users: int) -> np.ndarray:
    """Autoinformação média, ``-log2`` da fração de usuários que viu o item.

    Parameters
    ----------
    top_items : np.ndarray
        Índices recomendados.
    item_counts : np.ndarray
        Usuários por item no treino.
    n_users : int
        Total de usuários.

    Returns
    -------
    np.ndarray
        Novidade por usuário (maior é mais novo).

    Examples
    --------
    >>> compute_novelty(np.array([[0]]), np.array([1.0]), 2)
    array([1.])
    """
    probabilities = np.maximum(item_counts, 1) / n_users
    return (-np.log2(probabilities))[top_items].mean(axis=1)


def compute_average_popularity(
    top_items: np.ndarray, item_counts: np.ndarray, n_users: int
) -> np.ndarray:
    """Popularidade média dos itens recomendados (ARP), como fração de usuários.

    Parameters
    ----------
    top_items : np.ndarray
        Índices recomendados.
    item_counts : np.ndarray
        Usuários por item no treino.
    n_users : int
        Total de usuários.

    Returns
    -------
    np.ndarray
        Valor por usuário (maior indica mais viés).

    Examples
    --------
    >>> compute_average_popularity(np.array([[0]]), np.array([1.0]), 2)
    array([0.5])
    """
    return (item_counts / n_users)[top_items].mean(axis=1)


def compute_tail_share(top_items: np.ndarray, item_counts: np.ndarray) -> np.ndarray:
    """Fração da lista fora dos 20% de itens mais populares.

    Parameters
    ----------
    top_items : np.ndarray
        Índices recomendados.
    item_counts : np.ndarray
        Usuários por item no treino.

    Returns
    -------
    np.ndarray
        Fração de cauda longa por usuário.

    Examples
    --------
    >>> compute_tail_share(np.array([[0, 1]]), np.array([9.0, 1.0, 1.0, 1.0, 1.0]))
    array([0.5])
    """
    n_head = max(1, int(len(item_counts) * HEAD_FRACTION))
    is_tail = np.ones(len(item_counts), bool)
    is_tail[np.argsort(-item_counts, kind="stable")[:n_head]] = False
    return is_tail[top_items].mean(axis=1)


def compute_diversity(top_items: np.ndarray, item_genres: np.ndarray) -> np.ndarray:
    """Diversidade intralista: distância de Jaccard média entre gêneros.

    Parameters
    ----------
    top_items : np.ndarray
        Índices recomendados ``(n_users, k)``.
    item_genres : np.ndarray
        Matriz binária ``(n_items, n_genres)``.

    Returns
    -------
    np.ndarray
        Diversidade por usuário, entre 0 e 1.

    Examples
    --------
    >>> compute_diversity(np.array([[0, 1]]), np.array([[1, 0], [0, 1]]))
    array([1.])
    """
    k = top_items.shape[1]
    if k < 2:
        return np.zeros(len(top_items))
    pairs = np.triu_indices(k, 1)
    result = np.empty(len(top_items))
    for row, items in enumerate(top_items):
        genres = item_genres[items].astype(np.float64)
        shared = genres @ genres.T
        sizes = genres.sum(axis=1)
        union = sizes[:, None] + sizes[None, :] - shared
        similarity = np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)
        result[row] = 1 - similarity[pairs].mean()
    return result
