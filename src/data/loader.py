"""Leitura do zip (bronze) e padronização para a camada silver."""

import io
import logging
import zipfile
from pathlib import Path

import polars as pl

from schemas.dataset import MoviesSchema, RatingsSchema

logger = logging.getLogger(__name__)


def read_member(archive: Path, member: str) -> bytes:
    """Lê um arquivo de dentro do zip sem extraí-lo para o disco.

    Parameters
    ----------
    archive : Path
        Zip do MovieLens.
    member : str
        Caminho interno.

    Returns
    -------
    bytes
        Conteúdo do arquivo.

    Raises
    ------
    KeyError
        Se o arquivo não existir no zip.

    Examples
    --------
    >>> read_member(Path("ml-1m.zip"), "ml-1m/ratings.dat")
    """
    with zipfile.ZipFile(archive) as zip_file:
        return zip_file.read(member)


def read_dat(content: bytes, columns: list[str]) -> pl.DataFrame:
    """Lê o formato ``::`` (latin-1) do ml-1m.

    Parameters
    ----------
    content : bytes
        Bytes do arquivo ``.dat``.
    columns : list[str]
        Nomes das colunas.

    Returns
    -------
    pl.DataFrame
        Dados lidos.

    Examples
    --------
    >>> read_dat(b"1::2::5::978300760", ["a", "b", "c", "d"])
    """
    text = content.decode("latin-1").replace("::", "\t")
    return pl.read_csv(
        io.BytesIO(text.encode("utf-8")),
        separator="\t",
        has_header=False,
        new_columns=columns,
        quote_char=None,
    )


def load_ratings(archive: Path, name: str) -> pl.DataFrame:
    """Carrega, tipa, deduplica e valida as avaliações.

    Parameters
    ----------
    archive : Path
        Zip na camada bronze.
    name : str
        ``ml-latest-small`` ou ``ml-1m``.

    Returns
    -------
    pl.DataFrame
        Colunas ``user_id``, ``movie_id``, ``rating``, ``timestamp``.

    Raises
    ------
    pandera.errors.SchemaErrors
        Se os dados violarem o contrato.

    Examples
    --------
    >>> ratings = load_ratings(Path("ml-1m.zip"), "ml-1m")
    """
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    if name == "ml-1m":
        raw = read_dat(read_member(archive, f"{name}/ratings.dat"), columns)
    else:
        content = read_member(archive, f"{name}/ratings.csv")
        raw = pl.read_csv(io.BytesIO(content)).rename({"userId": "user_id", "movieId": "movie_id"})
    typed = raw.select(
        pl.col("user_id").cast(pl.Int64),
        pl.col("movie_id").cast(pl.Int64),
        pl.col("rating").cast(pl.Float64),
        pl.col("timestamp").cast(pl.Int64),
    )
    deduplicated = typed.sort("timestamp").unique(
        subset=["user_id", "movie_id"], keep="last", maintain_order=True
    )
    logger.info("Avaliações duplicadas removidas: %d", typed.height - deduplicated.height)
    return RatingsSchema.validate(deduplicated, lazy=True)


def load_movies(archive: Path, name: str) -> pl.DataFrame:
    """Carrega e valida os metadados dos filmes.

    Parameters
    ----------
    archive : Path
        Zip na camada bronze.
    name : str
        ``ml-latest-small`` ou ``ml-1m``.

    Returns
    -------
    pl.DataFrame
        Colunas ``movie_id``, ``title``, ``genres`` (separados por ``|``).

    Examples
    --------
    >>> movies = load_movies(Path("ml-1m.zip"), "ml-1m")
    """
    if name == "ml-1m":
        raw = read_dat(read_member(archive, f"{name}/movies.dat"), ["movie_id", "title", "genres"])
    else:
        content = read_member(archive, f"{name}/movies.csv")
        raw = pl.read_csv(io.BytesIO(content)).rename({"movieId": "movie_id"})
    typed = raw.select(
        pl.col("movie_id").cast(pl.Int64),
        pl.col("title").cast(pl.String),
        pl.col("genres").cast(pl.String),
    )
    return MoviesSchema.validate(typed, lazy=True)
