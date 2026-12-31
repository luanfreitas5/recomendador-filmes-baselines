"""Resumo com intervalos, fatias por atividade e relatório Markdown."""

from dataclasses import asdict
from typing import Any

import numpy as np

from evaluation.evaluator import EvaluationResult
from metrics.confidence import compare_paired_bootstrap, compute_bootstrap_interval

ACTIVITY_LABELS = ("pouco ativos", "intermediários", "muito ativos")


def build_summary(
    results: dict[str, EvaluationResult],
    k: int,
    n_boot: int,
    level: float,
    seed: int,
    reference: str = "popularity",
) -> dict[str, dict[str, Any]]:
    """Resume cada modelo com IC e a diferença pareada de NDCG contra a referência.

    Parameters
    ----------
    results : dict[str, EvaluationResult]
        Resultado por modelo, sobre os mesmos usuários.
    k : int
        Tamanho de lista resumido.
    n_boot : int
        Reamostragens.
    level : float
        Nível de confiança.
    seed : int
        Semente.
    reference : str, optional
        Modelo de referência, by default ``popularity``.

    Returns
    -------
    dict[str, dict[str, Any]]
        Métricas serializáveis em JSON.

    Examples
    --------
    >>> build_summary(results, 10, 2000, 0.95, 42)
    """
    summary = {}
    for name, result in results.items():
        row: dict[str, Any] = {
            metric: asdict(
                compute_bootstrap_interval(result.per_user[f"{metric}@{k}"], n_boot, level, seed)
            )
            for metric in (
                "recall",
                "ndcg",
                "map",
                "diversity",
                "novelty",
                "popularity",
                "tail_share",
            )
        }
        row["coverage"] = result.coverage[k]
        row["ndcg_delta"] = asdict(
            compare_paired_bootstrap(
                result.per_user[f"ndcg@{k}"],
                results[reference].per_user[f"ndcg@{k}"],
                n_boot,
                level,
                seed,
            )
        )
        summary[name] = row
    return summary


def build_activity_slices(
    results: dict[str, EvaluationResult], history_sizes: np.ndarray, k: int
) -> dict[str, dict[str, float]]:
    """NDCG médio por tercil de atividade dos usuários.

    Parameters
    ----------
    results : dict[str, EvaluationResult]
        Resultado por modelo.
    history_sizes : np.ndarray
        Tamanho do histórico de cada usuário avaliado.
    k : int
        Tamanho da lista.

    Returns
    -------
    dict[str, dict[str, float]]
        ``{modelo: {tercil: ndcg}}``.

    Examples
    --------
    >>> build_activity_slices(results, sizes, 10)
    """
    order = np.argsort(history_sizes, kind="stable")
    groups = np.array_split(order, len(ACTIVITY_LABELS))
    return {
        name: {
            label: float(result.per_user[f"ndcg@{k}"][group].mean())
            for label, group in zip(ACTIVITY_LABELS, groups, strict=True)
            if len(group)
        }
        for name, result in results.items()
    }


def format_interval(value: dict[str, float]) -> str:
    """Formata ``média (inferior–superior)``.

    Parameters
    ----------
    value : dict[str, float]
        Chaves ``mean``, ``low`` e ``high``.

    Returns
    -------
    str
        Texto formatado.

    Examples
    --------
    >>> format_interval({"mean": 0.1, "low": 0.05, "high": 0.15})
    '0.1000 (0.0500–0.1500)'
    """
    return f"{value['mean']:.4f} ({value['low']:.4f}–{value['high']:.4f})"


def build_table(header: list[str], rows: list[list[str]]) -> str:
    """Monta uma tabela Markdown.

    Parameters
    ----------
    header : list[str]
        Cabeçalhos.
    rows : list[list[str]]
        Linhas.

    Returns
    -------
    str
        Tabela.

    Examples
    --------
    >>> build_table(["a"], [["1"]])
    '| a |\\n|---|\\n| 1 |'
    """
    lines = [f"| {' | '.join(header)} |", "|" + "---|" * len(header)]
    lines += [f"| {' | '.join(row)} |" for row in rows]
    return "\n".join(lines)


def build_strategy_section(name: str, payload: dict[str, Any], k: int) -> str:
    """Gera a seção de um split.

    Parameters
    ----------
    name : str
        ``per_user`` ou ``global``.
    payload : dict[str, Any]
        Resultado do split.
    k : int
        Tamanho de lista.

    Returns
    -------
    str
        Markdown.

    Examples
    --------
    >>> build_strategy_section("per_user", payload, 10)
    """
    models = payload["summary"]
    accuracy = build_table(
        ["Modelo", f"Recall@{k}", f"NDCG@{k}", f"MAP@{k}", "ΔNDCG vs popularidade"],
        [
            [model, *(format_interval(row[m]) for m in ("recall", "ndcg", "map", "ndcg_delta"))]
            for model, row in models.items()
        ],
    )
    beyond = build_table(
        ["Modelo", "Cobertura", "Diversidade", "Novidade", "Popularidade média", "Cauda longa"],
        [
            [
                model,
                f"{row['coverage']:.3f}",
                *(
                    f"{row[m]['mean']:.3f}"
                    for m in ("diversity", "novelty", "popularity", "tail_share")
                ),
            ]
            for model, row in models.items()
        ],
    )
    slices = build_table(
        ["Modelo", *ACTIVITY_LABELS],
        [
            [model, *(f"{values.get(label, 0.0):.4f}" for label in ACTIVITY_LABELS)]
            for model, values in payload["activity_slices"].items()
        ],
    )
    cold = payload["cold_items"]
    shares = payload["cold_shares"]
    return "\n\n".join(
        [
            f"## Split `{name}`",
            f"Usuários avaliados: {payload['n_users']}. No teste, "
            f"{shares['cold_user_share']:.1%} das linhas são de usuários novos e "
            f"{shares['cold_item_share']:.1%} de itens novos.",
            accuracy,
            "### Além da acurácia",
            beyond,
            f"### NDCG@{k} por atividade do usuário",
            slices,
            "### Itens sem histórico",
            f"Recall@{k} entre {cold['n_cold_items']:.0f} itens novos "
            f"({cold['n_users']:.0f} usuários): gêneros {cold['content_recall']:.4f}, "
            f"aleatório {cold['random_recall']:.4f}.",
        ]
    )


def build_cold_start_section(rows: list[dict[str, Any]], k: int) -> str:
    """Tabela da simulação de usuários novos.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Registros com ``n_history``, ``model`` e ``ndcg``.
    k : int
        Tamanho de lista.

    Returns
    -------
    str
        Markdown.

    Examples
    --------
    >>> build_cold_start_section(rows, 10)
    """
    table = build_table(
        ["Interações conhecidas", "Modelo", f"NDCG@{k} (IC)"],
        [[str(r["n_history"]), r["model"], format_interval(r["ndcg"])] for r in rows],
    )
    return f"## Cold-start de usuários (split principal)\n\n{table}"


def build_report(payload: dict[str, Any]) -> str:
    """Monta o relatório completo.

    Parameters
    ----------
    payload : dict[str, Any]
        Conteúdo do JSON de métricas.

    Returns
    -------
    str
        Relatório Markdown.

    Examples
    --------
    >>> build_report(payload)
    """
    k = payload["config"]["evaluation"]["primary_k"]
    provenance = payload["provenance"]
    sections = [
        f"# Resultados — {payload['config']['dataset']['name']}",
        "Gerado automaticamente; não editar à mão. "
        f"Git `{provenance['git_sha']}`, dados `{provenance['data_sha256'][:12]}`, "
        f"seed {provenance['seed']}. Intervalos por bootstrap de usuários.",
        *(build_strategy_section(n, s, k) for n, s in payload["strategies"].items()),
        build_cold_start_section(payload["cold_start"], k),
    ]
    return "\n\n".join(sections) + "\n"
