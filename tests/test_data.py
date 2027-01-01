from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from data.downloader import download_dataset
from data.interactions import build_interaction_data, map_to_index
from data.loader import load_movies, load_ratings, read_dat
from data.splitter import compute_cold_shares, split_global, split_per_user


def build_client(content: bytes, calls: list[str], status: int = 200) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, content=content)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_download_is_idempotent_and_loads(tmp_path: Path, zip_bytes: bytes):
    calls: list[str] = []
    client = build_client(zip_bytes, calls)
    first = download_dataset("ml-latest-small", tmp_path, client=client)
    second = download_dataset("ml-latest-small", tmp_path, client=client)
    assert first == second
    assert len(calls) == 1
    assert load_ratings(first, "ml-latest-small").height == 800
    assert load_movies(first, "ml-latest-small").height == 30


def test_download_redownloads_corrupted_cache(tmp_path: Path, zip_bytes: bytes):
    calls: list[str] = []
    client = build_client(zip_bytes, calls)
    first = download_dataset("ml-latest-small", tmp_path, client=client)
    first.write_bytes(b"corrompido")
    second = download_dataset("ml-latest-small", tmp_path, client=client)
    assert second != first
    assert len(calls) == 2


def test_download_handles_repeated_timestamp(
    tmp_path: Path, zip_bytes: bytes, monkeypatch: pytest.MonkeyPatch
):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, tzinfo=tz)

    monkeypatch.setattr("data.downloader.datetime", FrozenDatetime)
    client = build_client(zip_bytes, [])
    first = download_dataset("ml-latest-small", tmp_path, client=client)
    second = download_dataset("ml-latest-small", tmp_path, force=True, client=client)
    assert second.parent.name > first.parent.name


def test_download_fails_fast_on_404(tmp_path: Path):
    calls: list[str] = []
    with pytest.raises(httpx.HTTPStatusError):
        download_dataset("ml-1m", tmp_path, client=build_client(b"", calls, status=404))
    assert len(calls) == 1


def test_download_rejects_non_zip(tmp_path: Path):
    with pytest.raises(RuntimeError):
        download_dataset("ml-1m", tmp_path, client=build_client(b"html", []))


def test_read_dat_parses_latin1():
    frame = read_dat("1::Amélie::Drama".encode("latin-1"), ["movie_id", "title", "genres"])
    assert frame["title"].to_list() == ["Amélie"]


def test_per_user_split_respects_time_order(ratings: pl.DataFrame):
    split = split_per_user(ratings, 0.2, 0.1, 5)
    assert split.train.height + split.validation.height + split.test.height == ratings.height
    last_train = split.train.group_by("user_id").agg(pl.col("timestamp").max().alias("last"))
    first_test = split.test.group_by("user_id").agg(pl.col("timestamp").min().alias("first"))
    joined = last_train.join(first_test, on="user_id")
    assert (joined["last"] <= joined["first"]).all()


def test_global_split_has_no_future_in_train(ratings: pl.DataFrame):
    split = split_global(ratings, 0.2, 0.1)
    assert (
        split.train["timestamp"].to_numpy().max() < split.validation["timestamp"].to_numpy().min()
    )
    assert split.validation["timestamp"].to_numpy().max() < split.test["timestamp"].to_numpy().min()


@settings(max_examples=30, deadline=None)
@given(history=st.integers(1, 40))
def test_per_user_split_never_loses_rows(history: int):
    frame = pl.DataFrame(
        {
            "user_id": [1] * history,
            "movie_id": list(range(1, history + 1)),
            "rating": [5.0] * history,
            "timestamp": list(range(1, history + 1)),
        }
    )
    split = split_per_user(frame, 0.2, 0.1, 5)
    assert split.train.height + split.validation.height + split.test.height == history
    assert split.train.height > 0


def test_cold_shares(ratings: pl.DataFrame):
    shares = compute_cold_shares(ratings, ratings.head(10))
    assert shares == {"cold_user_share": 0.0, "cold_item_share": 0.0}
    assert compute_cold_shares(ratings, ratings.clear())["cold_item_share"] == 0.0


def test_interaction_data_modes_and_cold_users(ratings: pl.DataFrame):
    positive = build_interaction_data(ratings, "positive", 4.0, extra_users=[999])
    every = build_interaction_data(ratings, "all", 4.0)
    weighted = build_interaction_data(ratings, "rating", 4.0)
    assert positive.matrix.nnz < every.matrix.nnz == positive.seen.nnz
    assert weighted.matrix.max() == 5.0
    assert positive.n_users == every.n_users + 1


def test_map_to_index_marks_unknown():
    assert map_to_index(np.array([2, 9]), np.array([1, 2])).tolist() == [1, -1]
    assert map_to_index(np.array([2]), np.array([])).tolist() == [-1]
