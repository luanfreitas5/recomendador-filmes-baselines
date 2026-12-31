"""Ponto de entrada da linha de comando."""

import argparse
import logging
from pathlib import Path

from config.logging import configure_logging
from config.settings import ROOT, load_settings
from data.downloader import download_dataset
from pipelines.experiment import run_experiment
from pipelines.preparation import run_preparation

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Cria o parser de argumentos.

    Returns
    -------
    argparse.ArgumentParser
        Parser.

    Examples
    --------
    >>> build_parser().parse_args(["--stage", "prepare"]).stage
    'prepare'
    """
    parser = argparse.ArgumentParser(description="Recomendadores clássicos no MovieLens.")
    parser.add_argument(
        "--stage", choices=["download", "prepare", "evaluate", "all"], default="all"
    )
    parser.add_argument("--dataset", choices=["ml-latest-small", "ml-1m"])
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--log-level")
    return parser


def run_pipeline(argv: list[str] | None = None) -> None:
    """Executa a etapa pedida.

    Parameters
    ----------
    argv : list[str] | None, optional
        Argumentos; None usa ``sys.argv``.

    Examples
    --------
    >>> run_pipeline(["--stage", "download"])
    """
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    settings = load_settings(args.config_dir, dataset_name=args.dataset)
    logger.info("Dataset: %s | etapa: %s", settings.dataset.name, args.stage)

    if args.stage == "download":
        download_dataset(settings.dataset.name, settings.paths.bronze, args.force_download)
    if args.stage in {"prepare", "all"}:
        run_preparation(settings, args.force_download)
    if args.stage in {"evaluate", "all"}:
        run_experiment(settings)


if __name__ == "__main__":
    run_pipeline()
