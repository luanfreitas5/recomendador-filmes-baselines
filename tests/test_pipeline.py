"""Integração ponta a ponta com dados sintéticos."""

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import main
from config.logging import create_daily_file_handler, rename_rotated_log
from config.settings import Settings, load_settings
from data.downloader import compute_file_hash
from pipelines.experiment import run_experiment
from pipelines.preparation import run_preparation


def seed_bronze(settings: Settings, content: bytes) -> None:
    """Grava um snapshot em cache para o pipeline não acessar a rede."""
    name = settings.dataset.name
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H%M%S%fZ")
    snapshot = settings.paths.bronze / name / stamp
    snapshot.mkdir(parents=True)
    archive = snapshot / f"{name}.zip"
    archive.write_bytes(content)
    (snapshot / "manifest.json").write_text(
        f'{{"sha256": "{compute_file_hash(archive)}"}}', encoding="utf-8"
    )


def test_full_pipeline(settings: Settings, zip_bytes: bytes):
    seed_bronze(settings, zip_bytes)
    run_preparation(settings)
    payload = run_experiment(settings)

    assert set(payload["strategies"]) == {"per_user", "global"}
    assert "recent_popularity" not in payload["strategies"]["per_user"]["summary"]
    assert "recent_popularity" in payload["strategies"]["global"]["summary"]
    assert {row["n_history"] for row in payload["cold_start"]} == {0, 3}
    assert (settings.paths.reports / "results_ml-latest-small.md").exists()
    assert (settings.paths.reports / "metrics" / "ml-latest-small.json").exists()


def test_config_rejects_unknown_keys(settings: Settings, tmp_path: Path):
    config_dir = tmp_path / "configs"
    path = config_dir / "paths.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "  typo: x\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(config_dir, root_dir=tmp_path)


def test_parser_and_log_naming(tmp_path: Path):
    assert main.build_parser().parse_args([]).stage == "all"
    assert Path(rename_rotated_log("logs/log.log.2026-09-27")).name == "log_2026-09-27.log"
    handler = create_daily_file_handler(str(tmp_path / "log.log"))
    handler.close()
    assert (tmp_path / "log.log").exists()
