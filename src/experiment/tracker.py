"""Registro no MLflow: um run pai por execução e um filho por modelo e split."""

from pathlib import Path
from typing import Any

import mlflow

SQLITE_PREFIX = "sqlite:///"


def configure_tracking(tracking_uri: str, experiment_name: str, root_dir: Path) -> None:
    """Configura o backend SQLite e o experimento.

    Parameters
    ----------
    tracking_uri : str
        URI do backend; caminhos SQLite relativos partem da raiz do projeto.
    experiment_name : str
        Nome do experimento.
    root_dir : Path
        Raiz do projeto.

    Examples
    --------
    >>> configure_tracking("sqlite:///mlruns/mlflow.db", "exp", Path("."))
    """
    if tracking_uri.startswith(SQLITE_PREFIX):
        database = Path(tracking_uri.removeprefix(SQLITE_PREFIX))
        database = database if database.is_absolute() else root_dir / database
        database.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"{SQLITE_PREFIX}{database.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        artifacts = (root_dir / "mlruns" / "artifacts").resolve().as_uri()
        mlflow.create_experiment(experiment_name, artifact_location=artifacts)
    mlflow.set_experiment(experiment_name)


def write_experiment_runs(payload: dict[str, Any], report_path: Path) -> None:
    """Registra parâmetros, métricas com IC e o relatório.

    Parameters
    ----------
    payload : dict[str, Any]
        Conteúdo do JSON de métricas.
    report_path : Path
        Relatório Markdown anexado ao run pai.

    Examples
    --------
    >>> write_experiment_runs(payload, Path("reports/results.md"))
    """
    provenance = payload["provenance"]
    tags = {
        "git_sha": str(provenance["git_sha"]),
        "data_sha256": str(provenance["data_sha256"]),
        "seed": str(provenance["seed"]),
    }
    dataset = payload["config"]["dataset"]["name"]
    with mlflow.start_run(run_name=dataset, tags=tags):
        mlflow.log_artifact(str(report_path))
        for strategy, result in payload["strategies"].items():
            for model, row in result["summary"].items():
                with mlflow.start_run(run_name=f"{model}-{strategy}", nested=True, tags=tags):
                    mlflow.log_params(
                        {"model": model, "split": strategy, **result["best_params"][model]}
                    )
                    mlflow.log_metrics(build_flat_metrics(row))


def build_flat_metrics(row: dict[str, Any]) -> dict[str, float]:
    """Achata intervalos em métricas escalares (``ndcg_low`` etc.).

    Parameters
    ----------
    row : dict[str, Any]
        Linha do resumo.

    Returns
    -------
    dict[str, float]
        Métricas para o MLflow.

    Examples
    --------
    >>> build_flat_metrics({"coverage": 0.5})
    {'coverage': 0.5}
    """
    flat: dict[str, float] = {}
    for name, value in row.items():
        if isinstance(value, dict):
            flat |= {f"{name}_{part}": number for part, number in value.items()}
        else:
            flat[name] = value
    return flat
