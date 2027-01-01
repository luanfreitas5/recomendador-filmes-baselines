"""Sementes e linhagem da execução."""

import logging
import os
import platform
import random
import shutil
import subprocess  # nosec B404
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

TRACKED_PACKAGES = ("implicit", "numpy", "polars", "scipy")


def configure_seeds(seed: int) -> None:
    """Fixa as fontes de aleatoriedade.

    Parameters
    ----------
    seed : int
        Semente.

    Examples
    --------
    >>> configure_seeds(42)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (bibliotecas que usam o estado global)


def read_git_sha(root_dir: Path) -> str:
    """Retorna o SHA do HEAD, com sufixo ``-dirty`` se houver alterações.

    Parameters
    ----------
    root_dir : Path
        Raiz do repositório.

    Returns
    -------
    str
        SHA ou ``sem-commit``.

    Examples
    --------
    >>> read_git_sha(Path("."))
    """
    git = shutil.which("git") or "git"
    try:
        sha = subprocess.check_output(  # nosec B603
            [git, "rev-parse", "HEAD"], cwd=root_dir, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(  # nosec B603
            [git, "status", "--porcelain"], cwd=root_dir, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        logger.warning("Sem commit Git: a execução não é rastreável pelo código.")
        return "sem-commit"
    if status:
        logger.warning("Árvore Git com alterações não commitadas.")
        return f"{sha}-dirty"
    return sha


def build_provenance(root_dir: Path, data_sha256: str, seed: int) -> dict[str, object]:
    """Reúne código, dados, ambiente e semente da execução.

    Parameters
    ----------
    root_dir : Path
        Raiz do repositório.
    data_sha256 : str
        Hash do zip de origem.
    seed : int
        Semente.

    Returns
    -------
    dict[str, object]
        Linhagem serializável.

    Examples
    --------
    >>> build_provenance(Path("."), "abc", 42)
    """
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": read_git_sha(root_dir),
        "data_sha256": data_sha256,
        "seed": seed,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in TRACKED_PACKAGES},
    }
