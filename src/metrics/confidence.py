"""Intervalos de confiança percentis por bootstrap de usuários."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    """Estimativa pontual com limites do intervalo."""

    mean: float
    low: float
    high: float


def compute_bootstrap_interval(
    values: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 42
) -> Interval:
    """Reamostra usuários e calcula o intervalo da média.

    Parameters
    ----------
    values : np.ndarray
        Uma métrica por usuário.
    n_boot : int, optional
        Número de reamostragens, by default 2000.
    level : float, optional
        Nível de confiança, by default 0.95.
    seed : int, optional
        Semente, by default 42.

    Returns
    -------
    Interval
        Média e limites.

    Raises
    ------
    ValueError
        Se ``values`` estiver vazio.

    Examples
    --------
    >>> compute_bootstrap_interval(np.array([0.0, 1.0, 1.0])).mean
    0.6666666666666666
    """
    if len(values) == 0:
        raise ValueError("Não há usuários para o bootstrap.")
    rng = np.random.default_rng(seed)
    means = np.array(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    )
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(values.mean()), float(low), float(high))


def compare_paired_bootstrap(
    first: np.ndarray,
    second: np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 42,
) -> Interval:
    """Intervalo da diferença ``first - second`` nos mesmos usuários.

    Parameters
    ----------
    first, second : np.ndarray
        Métrica por usuário de dois modelos, na mesma ordem.
    n_boot : int, optional
        Número de reamostragens, by default 2000.
    level : float, optional
        Nível de confiança, by default 0.95.
    seed : int, optional
        Semente, by default 42.

    Returns
    -------
    Interval
        Diferença média e limites.

    Raises
    ------
    ValueError
        Se os vetores tiverem tamanhos diferentes.

    Examples
    --------
    >>> compare_paired_bootstrap(np.array([1.0]), np.array([0.0])).mean
    1.0
    """
    if len(first) != len(second):
        raise ValueError("Comparação pareada exige os mesmos usuários.")
    return compute_bootstrap_interval(first - second, n_boot, level, seed)
