"""Ajuste na validação, avaliação no teste, relatório e rastreamento."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from config.logging import CONSOLE
from config.settings import Settings
from data.downloader import compute_file_hash, download_dataset
from data.interactions import InteractionData, build_interaction_data
from data.splitter import TemporalSplit, compute_cold_shares
from evaluation.cold_start import (
    build_genre_matrix,
    evaluate_cold_items,
    sample_cold_users,
    truncate_user_history,
)
from evaluation.evaluator import (
    EvaluationResult,
    EvaluationSet,
    build_evaluation_set,
    evaluate_model,
)
from evaluation.reports import build_activity_slices, build_report, build_summary
from experiment.reproducibility import build_provenance, configure_seeds
from experiment.tracker import configure_tracking, write_experiment_runs
from metrics.confidence import compute_bootstrap_interval
from models.base import Recommender
from models.factory import build_model, generate_param_grid
from pipelines.preparation import load_split
from visualization.plots import plot_cold_start, plot_coverage_tradeoff, plot_ndcg

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Fold:
    """Dados prontos para ajustar e avaliar modelos."""

    data: InteractionData
    eval_set: EvaluationSet
    genres: np.ndarray
    fallback: Recommender


def build_fold(
    train: pl.DataFrame, heldout: pl.DataFrame, movies: pl.DataFrame, settings: Settings
) -> Fold:
    """Indexa o treino e monta o conjunto avaliado.

    Parameters
    ----------
    train, heldout : pl.DataFrame
        Ajuste e avaliação.
    movies : pl.DataFrame
        Metadados.
    settings : Settings
        Configuração.

    Returns
    -------
    Fold
        Dados, avaliação, gêneros e fallback.

    Examples
    --------
    >>> build_fold(split.train, split.validation, movies, settings)
    """
    feedback = settings.feedback
    data = build_interaction_data(
        train,
        feedback.train_mode,
        feedback.positive_threshold,
        extra_users=heldout["user_id"].unique().to_numpy(),
    )
    eval_set = build_evaluation_set(data, heldout, feedback.positive_threshold)
    genres = build_genre_matrix(movies, data.item_ids)
    fallback = build_model("popularity", {}, settings.seed).fit(data)
    return Fold(data, eval_set, genres, fallback)


def evaluate_params(
    name: str, params: dict[str, Any], fold: Fold, settings: Settings
) -> EvaluationResult:
    """Ajusta e avalia uma combinação de hiperparâmetros.

    Parameters
    ----------
    name : str
        Modelo.
    params : dict[str, Any]
        Hiperparâmetros.
    fold : Fold
        Dados.
    settings : Settings
        Configuração.

    Returns
    -------
    EvaluationResult
        Métricas por usuário.

    Examples
    --------
    >>> evaluate_params("popularity", {}, fold, settings)
    """
    model = build_model(name, params, settings.seed).fit(fold.data)
    return evaluate_model(
        model,
        fold.fallback,
        fold.data,
        fold.eval_set,
        settings.evaluation.k_values,
        fold.genres,
        settings.evaluation.batch_size,
    )


def select_params(name: str, fold: Fold, settings: Settings) -> dict[str, Any]:
    """Escolhe a combinação com maior NDCG@k na validação.

    Parameters
    ----------
    name : str
        Modelo.
    fold : Fold
        Treino e validação.
    settings : Settings
        Configuração.

    Returns
    -------
    dict[str, Any]
        Melhores hiperparâmetros.

    Examples
    --------
    >>> select_params("item_knn", fold, settings)
    """
    candidates = generate_param_grid(settings.models[name])
    if len(candidates) == 1:
        return candidates[0]
    metric = f"ndcg@{settings.evaluation.primary_k}"
    scores = [
        evaluate_params(name, params, fold, settings).per_user[metric].mean()
        for params in candidates
    ]
    best = candidates[int(np.argmax(scores))]
    logger.info("%s: melhores parâmetros %s (NDCG=%.4f)", name, best, max(scores))
    return best


def list_models(strategy: str, settings: Settings) -> list[str]:
    """Modelos do split; popularidade recente exige corte global.

    Parameters
    ----------
    strategy : str
        Split.
    settings : Settings
        Configuração.

    Returns
    -------
    list[str]
        Nomes.

    Examples
    --------
    >>> list_models("per_user", settings)
    """
    return [n for n in settings.models if strategy == "global" or n != "recent_popularity"]


def run_strategy(
    strategy: str, split: TemporalSplit, movies: pl.DataFrame, settings: Settings
) -> dict[str, Any]:
    """Executa ajuste e teste de todos os modelos em um split.

    Parameters
    ----------
    strategy : str
        Split.
    split : TemporalSplit
        Partições.
    movies : pl.DataFrame
        Metadados.
    settings : Settings
        Configuração.

    Returns
    -------
    dict[str, Any]
        Resumo, parâmetros e fatias.

    Examples
    --------
    >>> run_strategy("per_user", split, movies, settings)
    """
    validation = build_fold(split.train, split.validation, movies, settings)
    fit_frame = pl.concat([split.train, split.validation])
    test = build_fold(fit_frame, split.test, movies, settings)

    results: dict[str, EvaluationResult] = {}
    best_params: dict[str, dict[str, Any]] = {}
    names = list_models(strategy, settings)
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=CONSOLE,
    )
    with progress:
        task = progress.add_task(f"Split {strategy}", total=len(names))
        for name in names:
            best_params[name] = select_params(name, validation, settings)
            results[name] = evaluate_params(name, best_params[name], test, settings)
            progress.advance(task)

    evaluation = settings.evaluation
    history = np.diff(test.data.seen.indptr)[test.eval_set.user_indices]
    return {
        "n_users": len(test.eval_set.user_indices),
        "best_params": best_params,
        "summary": build_summary(
            results,
            evaluation.primary_k,
            evaluation.n_bootstrap,
            evaluation.confidence_level,
            settings.seed,
        ),
        "activity_slices": build_activity_slices(results, history, evaluation.primary_k),
        "cold_shares": compute_cold_shares(fit_frame, split.test),
        "cold_items": evaluate_cold_items(
            fit_frame,
            split.test,
            movies,
            settings.feedback.positive_threshold,
            evaluation.primary_k,
            settings.seed,
        ),
    }


def run_cold_start(
    split: TemporalSplit,
    movies: pl.DataFrame,
    best_params: dict[str, dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    """Reajusta os modelos truncando o histórico de uma amostra de usuários.

    Parameters
    ----------
    split : TemporalSplit
        Split principal.
    movies : pl.DataFrame
        Metadados.
    best_params : dict
        Hiperparâmetros escolhidos na validação.
    settings : Settings
        Configuração.

    Returns
    -------
    list[dict[str, Any]]
        NDCG com IC por modelo e tamanho de histórico.

    Examples
    --------
    >>> run_cold_start(split, movies, best_params, settings)
    """
    config, evaluation = settings.cold_start, settings.evaluation
    fit_frame = pl.concat([split.train, split.validation])
    cohort = sample_cold_users(
        fit_frame, split.test, max(config.history_sizes), config.user_fraction, settings.seed
    )
    cohort_test = split.test.filter(pl.col("user_id").is_in(pl.Series(cohort).implode()))
    rows = []
    for n_history in config.history_sizes:
        truncated = truncate_user_history(fit_frame, cohort, n_history)
        fold = build_fold(truncated, cohort_test, movies, settings)
        for name, params in best_params.items():
            result = evaluate_params(name, params, fold, settings)
            interval = compute_bootstrap_interval(
                result.per_user[f"ndcg@{evaluation.primary_k}"],
                evaluation.n_bootstrap,
                evaluation.confidence_level,
                settings.seed,
            )
            rows.append(
                {
                    "n_history": n_history,
                    "model": name,
                    "ndcg": {"mean": interval.mean, "low": interval.low, "high": interval.high},
                }
            )
        logger.info("Cold-start com %d interações concluído.", n_history)
    return rows


def save_outputs(payload: dict[str, Any], settings: Settings) -> Path:
    """Grava JSON, relatório e figuras versionáveis.

    Parameters
    ----------
    payload : dict[str, Any]
        Resultados.
    settings : Settings
        Configuração.

    Returns
    -------
    Path
        Caminho do relatório.

    Examples
    --------
    >>> save_outputs(payload, settings)
    """
    name = settings.dataset.name
    reports = settings.paths.reports
    (reports / "metrics").mkdir(parents=True, exist_ok=True)
    (reports / "metrics" / f"{name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = reports / f"results_{name}.md"
    report_path.write_text(build_report(payload), encoding="utf-8")

    k = settings.evaluation.primary_k
    figures = reports / "figures"
    for strategy, result in payload["strategies"].items():
        plot_ndcg(result["summary"], k, figures, f"{name}_{strategy}_ndcg")
        plot_coverage_tradeoff(result["summary"], k, figures, f"{name}_{strategy}_coverage")
    plot_cold_start(payload["cold_start"], k, figures, f"{name}_cold_start")
    return report_path


def run_experiment(settings: Settings) -> dict[str, Any]:
    """Executa o experimento completo a partir da camada gold.

    Parameters
    ----------
    settings : Settings
        Configuração.

    Returns
    -------
    dict[str, Any]
        Conteúdo gravado em ``reports/metrics``.

    Raises
    ------
    FileNotFoundError
        Se os dados não tiverem sido preparados.

    Examples
    --------
    >>> run_experiment(settings)
    """
    configure_seeds(settings.seed)
    name = settings.dataset.name
    movies = pl.read_parquet(settings.paths.silver / name / "movies.parquet")
    archive = download_dataset(name, settings.paths.bronze)

    splits = {s: load_split(settings, s) for s in settings.split.strategies}
    strategies = {s: run_strategy(s, split, movies, settings) for s, split in splits.items()}
    primary = settings.split.primary
    payload = {
        "config": settings.model_dump(mode="json", exclude={"root_dir", "paths"}),
        "provenance": build_provenance(
            settings.root_dir, compute_file_hash(archive), settings.seed
        ),
        "strategies": strategies,
        "cold_start": run_cold_start(
            splits[primary], movies, strategies[primary]["best_params"], settings
        ),
    }
    report_path = save_outputs(payload, settings)
    configure_tracking(
        settings.experiment.tracking_uri, settings.experiment.name, settings.root_dir
    )
    write_experiment_runs(payload, report_path)
    logger.info("Relatório gravado em %s", report_path)
    return payload
