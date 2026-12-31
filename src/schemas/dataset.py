"""Schemas pandera das avaliações e dos filmes."""

import pandera.polars as pa

VALID_RATINGS = [value / 2 for value in range(1, 11)]


class RatingsSchema(pa.DataFrameModel):
    """Uma linha por par usuário-filme."""

    user_id: int = pa.Field(gt=0)
    movie_id: int = pa.Field(gt=0)
    rating: float = pa.Field(isin=VALID_RATINGS)
    timestamp: int = pa.Field(gt=0)

    class Config:
        """Rejeita colunas inesperadas."""

        strict = True


class MoviesSchema(pa.DataFrameModel):
    """Uma linha por filme."""

    movie_id: int = pa.Field(gt=0, unique=True)
    title: str
    genres: str

    class Config:
        """Rejeita colunas inesperadas."""

        strict = True
