"""Cold-start: usuários com poucas interações e itens sem histórico."""

import numpy as np
import polars as pl

from data.interactions import map_to_index

NO_GENRE = "(no genres listed)"


def build_genre_matrix(movies: pl.DataFrame, item_ids: np.ndarray) -> np.ndarray:
    """Matriz binária item × gênero, na ordem de ``item_ids``.

    Parameters
    ----------
    movies : pl.DataFrame
        Metadados com ``movie_id`` e ``genres``.
    item_ids : np.ndarray
        Filmes desejados.

    Returns
    -------
    np.ndarray
        Matriz ``(len(item_ids), n_genres)``.

    Examples
    --------
    >>> build_genre_matrix(movies, np.array([1, 2]))
    """
    lookup = dict(zip(movies["movie_id"].to_list(), movies["genres"].to_list(), strict=True))
    vocabulary = sorted(
        {genre for text in lookup.values() for genre in text.split("|")} - {NO_GENRE}
    )
    positions = {genre: column for column, genre in enumerate(vocabulary)}
    matrix = np.zeros((len(item_ids), len(vocabulary)), dtype=np.float64)
    for row, item in enumerate(item_ids.tolist()):
        for genre in lookup.get(item, "").split("|"):
            if genre in positions:
                matrix[row, positions[genre]] = 1.0
    return matrix


def truncate_user_history(train: pl.DataFrame, users: np.ndarray, n_history: int) -> pl.DataFrame:
    """Mantém só as ``n_history`` primeiras interações dos usuários escolhidos.

    Parameters
    ----------
    train : pl.DataFrame
        Treino completo.
    users : np.ndarray
        Usuários tratados como novos.
    n_history : int
        Interações mantidas.

    Returns
    -------
    pl.DataFrame
        Treino truncado; os demais usuários não mudam.

    Examples
    --------
    >>> truncate_user_history(train, np.array([1]), 3)
    """
    cohort = pl.col("user_id").is_in(pl.Series(users).implode())
    position = pl.int_range(pl.len()).over("user_id")
    return (
        train.sort(["user_id", "timestamp", "movie_id"])
        .with_columns(position=position)
        .filter(~cohort | (pl.col("position") < n_history))
        .drop("position")
    )


def sample_cold_users(
    train: pl.DataFrame, test: pl.DataFrame, min_history: int, fraction: float, seed: int
) -> np.ndarray:
    """Sorteia usuários com teste e histórico suficiente para serem truncados.

    Parameters
    ----------
    train, test : pl.DataFrame
        Partições de ajuste e avaliação.
    min_history : int
        Histórico mínimo no treino.
    fraction : float
        Fração dos elegíveis.
    seed : int
        Semente.

    Returns
    -------
    np.ndarray
        Identificadores ordenados.

    Raises
    ------
    ValueError
        Se não houver usuário elegível.

    Examples
    --------
    >>> sample_cold_users(train, test, 10, 0.2, 42)
    """
    eligible = (
        train.group_by("user_id").len().filter(pl.col("len") >= min_history)["user_id"].to_numpy()
    )
    eligible = np.intersect1d(eligible, test["user_id"].to_numpy())
    if len(eligible) == 0:
        raise ValueError("Não há usuários elegíveis para a simulação de cold-start.")
    size = max(1, int(len(eligible) * fraction))
    return np.sort(np.random.default_rng(seed).choice(eligible, size=size, replace=False))


def evaluate_cold_items(
    train: pl.DataFrame,
    test: pl.DataFrame,
    movies: pl.DataFrame,
    positive_threshold: float,
    k: int,
    seed: int,
) -> dict[str, float]:
    """Compara perfil de gêneros e acaso ao ordenar apenas itens sem histórico.

    Filtragem colaborativa não pontua itens novos; o conteúdo é a estratégia
    de cold-start de item.

    Parameters
    ----------
    train, test : pl.DataFrame
        Partições de ajuste e avaliação.
    movies : pl.DataFrame
        Metadados com gêneros.
    positive_threshold : float
        Nota mínima para ser relevante.
    k : int
        Tamanho da lista.
    seed : int
        Semente do baseline aleatório.

    Returns
    -------
    dict[str, float]
        ``n_cold_items``, ``n_users``, ``content_recall`` e ``random_recall``.

    Examples
    --------
    >>> evaluate_cold_items(train, test, movies, 4.0, 10, 42)
    """
    warm = train["movie_id"].unique()
    cold_test = test.filter(~pl.col("movie_id").is_in(warm.implode()))
    cold_items = np.sort(cold_test["movie_id"].unique().to_numpy())
    relevant = (
        cold_test.filter(pl.col("rating") >= positive_threshold)
        .group_by("user_id")
        .agg("movie_id")
        .sort("user_id")
    )
    liked = dict(
        train.filter(pl.col("rating") >= positive_threshold)
        .group_by("user_id")
        .agg("movie_id")
        .iter_rows()
    )
    warm_items = np.sort(warm.to_numpy())
    genres = build_genre_matrix(movies, np.concatenate([warm_items, cold_items]))
    warm_genres, cold_genres = genres[: len(warm_items)], genres[len(warm_items) :]
    norms = np.linalg.norm(cold_genres, axis=1)
    rng = np.random.default_rng(seed)

    content, chance = [], []
    for user, items in relevant.iter_rows():
        if user not in liked:
            continue
        history = map_to_index(np.asarray(liked[user]), warm_items)
        profile = warm_genres[history].mean(axis=0)
        scale = norms * np.linalg.norm(profile)
        scores = np.divide(
            cold_genres @ profile, scale, out=np.zeros(len(cold_items)), where=scale > 0
        )
        denominator = min(k, len(items))
        best = cold_items[np.argsort(-scores, kind="stable")[:k]]
        drawn = rng.permutation(cold_items)[:k]
        content.append(np.isin(best, items).sum() / denominator)
        chance.append(np.isin(drawn, items).sum() / denominator)

    return {
        "n_cold_items": float(len(cold_items)),
        "n_users": float(len(content)),
        "content_recall": float(np.mean(content)) if content else 0.0,
        "random_recall": float(np.mean(chance)) if chance else 0.0,
    }
