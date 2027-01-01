"""Splits temporais de treino, validação e teste."""

import logging
from dataclasses import dataclass

import polars as pl

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TemporalSplit:
    """Partições temporais de um mesmo conjunto de avaliações."""

    train: pl.DataFrame
    validation: pl.DataFrame
    test: pl.DataFrame


def split_per_user(
    ratings: pl.DataFrame, test_fraction: float, validation_fraction: float, min_history: int
) -> TemporalSplit:
    """Separa as últimas interações de cada usuário para validação e teste.

    A ordem é respeitada dentro de cada usuário, mas o treino pode conter
    interações de *outros* usuários posteriores ao teste de um usuário. Por
    isso o split global é reportado como análise de sensibilidade.

    Parameters
    ----------
    ratings : pl.DataFrame
        Avaliações da camada silver.
    test_fraction : float
        Fração final do histórico de cada usuário usada como teste.
    validation_fraction : float
        Fração imediatamente anterior, usada como validação.
    min_history : int
        Usuários com menos interações ficam inteiramente no treino.

    Returns
    -------
    TemporalSplit
        Partições disjuntas.

    Examples
    --------
    >>> split = split_per_user(ratings, 0.2, 0.1, 5)
    """
    ranked = ratings.sort(["user_id", "timestamp", "movie_id"]).with_columns(
        position=pl.int_range(pl.len()).over("user_id"),
        history=pl.len().over("user_id"),
    )
    n_test = (pl.col("history") * test_fraction).ceil().cast(pl.Int64)
    n_validation = (pl.col("history") * validation_fraction).ceil().cast(pl.Int64)
    eligible = pl.col("history") >= min_history
    labeled = ranked.with_columns(
        partition=pl.when(eligible & (pl.col("position") >= pl.col("history") - n_test))
        .then(pl.lit("test"))
        .when(eligible & (pl.col("position") >= pl.col("history") - n_test - n_validation))
        .then(pl.lit("validation"))
        .otherwise(pl.lit("train"))
    )
    parts = {
        name: labeled.filter(pl.col("partition") == name).select(ratings.columns)
        for name in ("train", "validation", "test")
    }
    return TemporalSplit(**parts)


def split_global(
    ratings: pl.DataFrame, test_fraction: float, validation_fraction: float
) -> TemporalSplit:
    """Aplica dois cortes temporais iguais para todos os usuários.

    Parameters
    ----------
    ratings : pl.DataFrame
        Avaliações da camada silver.
    test_fraction : float
        Fração mais recente das interações usada como teste.
    validation_fraction : float
        Fração anterior ao teste, usada como validação.

    Returns
    -------
    TemporalSplit
        ``treino < corte_validação <= validação < corte_teste <= teste``.

    Examples
    --------
    >>> split = split_global(ratings, 0.2, 0.1)
    """
    timestamps = ratings["timestamp"]
    test_cutoff = timestamps.quantile(1 - test_fraction, interpolation="nearest")
    validation_cutoff = timestamps.quantile(
        1 - test_fraction - validation_fraction, interpolation="nearest"
    )
    time = pl.col("timestamp")
    logger.info("Cortes globais: validação=%d teste=%d", validation_cutoff, test_cutoff)
    return TemporalSplit(
        train=ratings.filter(time < validation_cutoff),
        validation=ratings.filter((time >= validation_cutoff) & (time < test_cutoff)),
        test=ratings.filter(time >= test_cutoff),
    )


def compute_cold_shares(train: pl.DataFrame, heldout: pl.DataFrame) -> dict[str, float]:
    """Mede a fração de linhas avaliadas com usuário ou item ausente do treino.

    Parameters
    ----------
    train : pl.DataFrame
        Partição de ajuste.
    heldout : pl.DataFrame
        Partição avaliada.

    Returns
    -------
    dict[str, float]
        ``cold_user_share`` e ``cold_item_share``.

    Examples
    --------
    >>> compute_cold_shares(split.train, split.test)
    """
    if heldout.is_empty():
        return {"cold_user_share": 0.0, "cold_item_share": 0.0}
    flags = heldout.select(
        cold_user=~pl.col("user_id").is_in(train["user_id"].unique().implode()),
        cold_item=~pl.col("movie_id").is_in(train["movie_id"].unique().implode()),
    )
    return {
        "cold_user_share": float(flags["cold_user"].sum() / flags.height),
        "cold_item_share": float(flags["cold_item"].sum() / flags.height),
    }
