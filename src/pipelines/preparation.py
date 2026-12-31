"""Pipeline de dados: bronze → silver → gold."""

import logging
from dataclasses import fields
from pathlib import Path

import polars as pl

from config.settings import Settings
from data.downloader import download_dataset
from data.loader import load_movies, load_ratings
from data.splitter import TemporalSplit, split_global, split_per_user
from schemas.dataset import RatingsSchema

logger = logging.getLogger(__name__)


def save_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Grava um Parquet criando o diretório.

    Parameters
    ----------
    frame : pl.DataFrame
        Dados.
    path : Path
        Destino.

    Examples
    --------
    >>> save_parquet(df, Path("data/silver/x.parquet"))
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


def build_split(ratings: pl.DataFrame, strategy: str, settings: Settings) -> TemporalSplit:
    """Aplica a estratégia de split configurada.

    Parameters
    ----------
    ratings : pl.DataFrame
        Camada silver.
    strategy : str
        ``per_user`` ou ``global``.
    settings : Settings
        Configuração.

    Returns
    -------
    TemporalSplit
        Partições.

    Examples
    --------
    >>> build_split(ratings, "per_user", settings)
    """
    split = settings.split
    if strategy == "global":
        return split_global(ratings, split.test_fraction, split.validation_fraction)
    return split_per_user(
        ratings, split.test_fraction, split.validation_fraction, split.min_history
    )


def load_split(settings: Settings, strategy: str) -> TemporalSplit:
    """Lê as partições da camada gold, validando o contrato.

    Parameters
    ----------
    settings : Settings
        Configuração.
    strategy : str
        ``per_user`` ou ``global``.

    Returns
    -------
    TemporalSplit
        Partições.

    Raises
    ------
    FileNotFoundError
        Se a preparação não tiver sido executada.

    Examples
    --------
    >>> load_split(settings, "per_user")
    """
    directory = settings.paths.gold / settings.dataset.name / strategy
    return TemporalSplit(
        **{
            field.name: RatingsSchema.validate(pl.read_parquet(directory / f"{field.name}.parquet"))
            for field in fields(TemporalSplit)
        }
    )


def run_preparation(settings: Settings, force_download: bool = False) -> None:
    """Executa ingestão, limpeza e splits.

    Parameters
    ----------
    settings : Settings
        Configuração.
    force_download : bool, optional
        Ignora o cache, by default False.

    Examples
    --------
    >>> run_preparation(settings)
    """
    name = settings.dataset.name
    archive = download_dataset(name, settings.paths.bronze, force=force_download)
    ratings = load_ratings(archive, name)
    movies = load_movies(archive, name)
    save_parquet(ratings, settings.paths.silver / name / "ratings.parquet")
    save_parquet(movies, settings.paths.silver / name / "movies.parquet")

    for strategy in settings.split.strategies:
        split = build_split(ratings, strategy, settings)
        for field in fields(TemporalSplit):
            frame = getattr(split, field.name)
            save_parquet(frame, settings.paths.gold / name / strategy / f"{field.name}.parquet")
            logger.info("%s/%s: %d linhas", strategy, field.name, frame.height)
