"""Avaliador único para todos os modelos: ranking completo, sem negativos amostrados."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from data.interactions import InteractionData, map_to_index
from metrics.beyond_accuracy import (
    compute_average_popularity,
    compute_coverage,
    compute_diversity,
    compute_novelty,
    compute_tail_share,
)
from metrics.ranking import compute_ranking_metrics
from models.base import Recommender


@dataclass(frozen=True)
class EvaluationSet:
    """Usuários avaliados e seus itens relevantes."""

    user_indices: np.ndarray
    relevant: list[np.ndarray]
    n_relevant: np.ndarray


@dataclass(frozen=True)
class EvaluationResult:
    """Valores por usuário (chave ``métrica@k``), cobertura por k e listas geradas."""

    per_user: dict[str, np.ndarray]
    coverage: dict[int, float]
    top_items: np.ndarray


def build_evaluation_set(
    data: InteractionData, heldout: pl.DataFrame, positive_threshold: float
) -> EvaluationSet:
    """Agrupa os positivos do período avaliado por usuário.

    Itens fora do treino permanecem em ``n_relevant`` e contam como erro.

    Parameters
    ----------
    data : InteractionData
        Deve conter todos os usuários avaliados (use ``extra_users``).
    heldout : pl.DataFrame
        Partição de validação ou teste.
    positive_threshold : float
        Nota mínima para ser relevante.

    Returns
    -------
    EvaluationSet
        Apenas usuários com ao menos um item relevante.

    Raises
    ------
    ValueError
        Se nenhum usuário puder ser avaliado.

    Examples
    --------
    >>> eval_set = build_evaluation_set(data, split.test, 4.0)
    """
    grouped = (
        heldout.filter(pl.col("rating") >= positive_threshold)
        .group_by("user_id")
        .agg("movie_id")
        .sort("user_id")
    )
    user_indices = map_to_index(grouped["user_id"].to_numpy(), data.user_ids)
    keep = user_indices >= 0
    if not keep.any():
        raise ValueError("Nenhum usuário com item relevante para avaliar.")
    lists = [
        np.asarray(items, dtype=np.int64)
        for items, valid in zip(grouped["movie_id"].to_list(), keep, strict=True)
        if valid
    ]
    relevant = []
    for items in lists:
        columns = map_to_index(items, data.item_ids)
        relevant.append(columns[columns >= 0])
    n_relevant = np.array([len(items) for items in lists])
    return EvaluationSet(user_indices[keep], relevant, n_relevant)


def recommend_top_k(
    model: Recommender,
    fallback: Recommender,
    data: InteractionData,
    user_indices: np.ndarray,
    k: int,
    batch_size: int = 512,
) -> np.ndarray:
    """Gera listas top-k sem itens já vistos.

    Usuários sem nenhum sinal positivo no treino recebem o ``fallback``
    (estratégia de cold-start de usuário).

    Parameters
    ----------
    model : Recommender
        Modelo ajustado.
    fallback : Recommender
        Modelo ajustado usado em usuários sem histórico.
    data : InteractionData
        Treino.
    user_indices : np.ndarray
        Usuários a atender.
    k : int
        Tamanho da lista.
    batch_size : int, optional
        Usuários por lote, by default 512.

    Returns
    -------
    np.ndarray
        Índices de itens ``(n_users, min(k, n_items))``.

    Examples
    --------
    >>> recommend_top_k(model, popularity, data, np.array([0, 1]), k=10)
    """
    k = min(k, data.n_items)
    history_size = np.diff(data.matrix.indptr)
    batches = []
    for start in range(0, len(user_indices), batch_size):
        users = user_indices[start : start + batch_size]
        scores = np.array(model.score(users), dtype=np.float64)
        cold = history_size[users] == 0
        if cold.any():
            scores[cold] = fallback.score(users[cold])
        rows, cols = data.seen[users].nonzero()
        scores[rows, cols] = -np.inf
        batches.append(np.argsort(-scores, axis=1, kind="stable")[:, :k])
    return np.vstack(batches)


def evaluate_model(
    model: Recommender,
    fallback: Recommender,
    data: InteractionData,
    eval_set: EvaluationSet,
    k_values: list[int],
    item_genres: np.ndarray,
    batch_size: int = 512,
) -> EvaluationResult:
    """Calcula todas as métricas de um modelo ajustado.

    Parameters
    ----------
    model, fallback : Recommender
        Modelo avaliado e fallback de cold-start.
    data : InteractionData
        Treino.
    eval_set : EvaluationSet
        Usuários e relevantes.
    k_values : list[int]
        Tamanhos de lista.
    item_genres : np.ndarray
        Gêneros por item do treino.
    batch_size : int, optional
        Usuários por lote, by default 512.

    Returns
    -------
    EvaluationResult
        Métricas por usuário e cobertura.

    Examples
    --------
    >>> result = evaluate_model(model, pop, data, eval_set, [10], genres)
    """
    top = recommend_top_k(model, fallback, data, eval_set.user_indices, max(k_values), batch_size)
    hits = np.stack(
        [np.isin(items, relevant) for items, relevant in zip(top, eval_set.relevant, strict=True)]
    )
    counts = data.count_item_users()
    per_user: dict[str, np.ndarray] = {}
    coverage: dict[int, float] = {}
    for k in k_values:
        listed = top[:, :k]
        ranking = compute_ranking_metrics(hits, eval_set.n_relevant, k)
        per_user |= {f"{name}@{k}": values for name, values in ranking.items()}
        per_user[f"novelty@{k}"] = compute_novelty(listed, counts, data.n_users)
        per_user[f"popularity@{k}"] = compute_average_popularity(listed, counts, data.n_users)
        per_user[f"tail_share@{k}"] = compute_tail_share(listed, counts)
        per_user[f"diversity@{k}"] = compute_diversity(listed, item_genres)
        coverage[k] = compute_coverage(listed, data.n_items)
    return EvaluationResult(per_user, coverage, top)
