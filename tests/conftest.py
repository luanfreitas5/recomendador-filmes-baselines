"""Dados sintéticos: nenhum teste acessa a rede ou o MovieLens real."""

import io
import shutil
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from config.settings import ROOT, Settings, load_settings

N_USERS, N_MOVIES = 40, 30
SMALL_GRIDS = {
    "random": {},
    "popularity": {},
    "recent_popularity": {"window_days": [1]},
    "item_knn": {"n_neighbors": [5], "shrinkage": [0.0]},
    "als": {
        "factors": [4],
        "regularization": [0.1],
        "alpha": [1.0],
        "iterations": [2],
        "weighting": ["bm25"],
    },
    "bpr": {
        "factors": [4],
        "learning_rate": [0.05],
        "regularization": [0.01],
        "iterations": [2],
    },
}


@pytest.fixture(scope="session")
def ratings() -> pl.DataFrame:
    """Dois grupos de usuários que preferem metades diferentes do catálogo."""
    rng = np.random.default_rng(0)
    rows = []
    for user in range(1, N_USERS + 1):
        movies = rng.choice(N_MOVIES, size=20, replace=False) + 1
        for movie in movies:
            likes = (movie <= N_MOVIES // 2) == (user % 2 == 0)
            rows.append(
                {
                    "user_id": user,
                    "movie_id": int(movie),
                    "rating": 5.0 if likes else 2.0,
                    "timestamp": int(rng.integers(1_000_000, 2_000_000)),
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture(scope="session")
def movies() -> pl.DataFrame:
    """Metadados com dois gêneros."""
    ids = list(range(1, N_MOVIES + 1))
    return pl.DataFrame(
        {
            "movie_id": ids,
            "title": [f"Filme {i}" for i in ids],
            "genres": ["Drama" if i <= N_MOVIES // 2 else "Comedy" for i in ids],
        }
    )


@pytest.fixture(scope="session")
def zip_bytes(ratings: pl.DataFrame, movies: pl.DataFrame) -> bytes:
    """Zip no formato do ml-latest-small."""
    buffer = io.BytesIO()
    renamed = ratings.rename({"user_id": "userId", "movie_id": "movieId"})
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ml-latest-small/ratings.csv", renamed.write_csv())
        archive.writestr(
            "ml-latest-small/movies.csv", movies.rename({"movie_id": "movieId"}).write_csv()
        )
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Configuração temporária com grades mínimas."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    config_dir = tmp_path / "configs"
    shutil.copytree(ROOT / "configs", config_dir)
    config = yaml.safe_load((config_dir / "config.yaml").read_text(encoding="utf-8"))
    config["evaluation"]["n_bootstrap"] = 50
    config["cold_start"] = {"history_sizes": [0, 3], "user_fraction": 0.5}
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (config_dir / "model_params.yaml").write_text(
        yaml.safe_dump({"models": SMALL_GRIDS}), encoding="utf-8"
    )
    return load_settings(config_dir, root_dir=tmp_path)
