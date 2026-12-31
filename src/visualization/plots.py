"""Figuras em PNG (300 dpi) e SVG."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

COLOR = "#2a6f97"


def save_figure(figure: Figure, directory: Path, name: str) -> None:
    """Salva a figura em PNG e SVG e a fecha.

    Parameters
    ----------
    figure : Figure
        Figura.
    directory : Path
        Pasta de destino.
    name : str
        Nome sem extensão.

    Examples
    --------
    >>> save_figure(fig, Path("reports/figures"), "ndcg")
    """
    directory.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for extension in ("png", "svg"):
        figure.savefig(directory / f"{name}.{extension}", dpi=300)
    plt.close(figure)


def plot_ndcg(summary: dict[str, dict[str, Any]], k: int, directory: Path, name: str) -> None:
    """Barras de NDCG com IC.

    Parameters
    ----------
    summary : dict
        Resumo por modelo.
    k : int
        Tamanho de lista.
    directory : Path
        Pasta de destino.
    name : str
        Nome do arquivo.

    Examples
    --------
    >>> plot_ndcg(summary, 10, Path("figs"), "ndcg")
    """
    models = list(summary)
    means = [summary[m]["ndcg"]["mean"] for m in models]
    errors = [
        [summary[m]["ndcg"]["mean"] - summary[m]["ndcg"]["low"] for m in models],
        [summary[m]["ndcg"]["high"] - summary[m]["ndcg"]["mean"] for m in models],
    ]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(models, means, yerr=errors, capsize=4, color=COLOR)
    axis.set_title(f"NDCG@{k} por modelo (IC por bootstrap)")
    axis.set_xlabel("Modelo")
    axis.set_ylabel(f"NDCG@{k}")
    save_figure(figure, directory, name)


def plot_coverage_tradeoff(
    summary: dict[str, dict[str, Any]], k: int, directory: Path, name: str
) -> None:
    """Dispersão de cobertura contra NDCG.

    Parameters
    ----------
    summary : dict
        Resumo por modelo.
    k : int
        Tamanho de lista.
    directory : Path
        Pasta de destino.
    name : str
        Nome do arquivo.

    Examples
    --------
    >>> plot_coverage_tradeoff(summary, 10, Path("figs"), "tradeoff")
    """
    figure, axis = plt.subplots(figsize=(6, 4.5))
    for model, row in summary.items():
        point = (row["coverage"], row["ndcg"]["mean"])
        axis.scatter(*point, color=COLOR)
        axis.annotate(model, point, textcoords="offset points", xytext=(4, 4))
    axis.set_title("Acurácia versus cobertura do catálogo")
    axis.set_xlabel(f"Cobertura@{k}")
    axis.set_ylabel(f"NDCG@{k}")
    save_figure(figure, directory, name)


def plot_cold_start(rows: list[dict[str, Any]], k: int, directory: Path, name: str) -> None:
    """NDCG em função do histórico conhecido.

    Parameters
    ----------
    rows : list[dict]
        Registros da simulação.
    k : int
        Tamanho de lista.
    directory : Path
        Pasta de destino.
    name : str
        Nome do arquivo.

    Examples
    --------
    >>> plot_cold_start(rows, 10, Path("figs"), "cold")
    """
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for model in dict.fromkeys(r["model"] for r in rows):
        points = [(r["n_history"], r["ndcg"]["mean"]) for r in rows if r["model"] == model]
        axis.plot(*zip(*points, strict=True), marker="o", label=model)
    axis.set_title("Cold-start de usuários")
    axis.set_xlabel("Interações conhecidas")
    axis.set_ylabel(f"NDCG@{k}")
    axis.legend()
    save_figure(figure, directory, name)
