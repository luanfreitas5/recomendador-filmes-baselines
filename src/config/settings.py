"""Configurações tipadas. Precedência: CLI > variáveis de ambiente > YAML."""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = ("config.yaml", "paths.yaml", "model_params.yaml")
Strategy = Literal["per_user", "global"]


class StrictModel(BaseModel):
    """Base que rejeita chaves desconhecidas."""

    model_config = ConfigDict(extra="forbid")


class DatasetConfig(StrictModel):
    """Versão do MovieLens usada."""

    name: Literal["ml-latest-small", "ml-1m"]


class FeedbackConfig(StrictModel):
    """Como as notas viram sinal de treino e relevância."""

    positive_threshold: float = Field(ge=0.5, le=5)
    train_mode: Literal["positive", "all", "rating"]


class SplitConfig(StrictModel):
    """Parâmetros dos splits temporais."""

    primary: Strategy
    strategies: list[Strategy] = Field(min_length=1)
    test_fraction: float = Field(gt=0, lt=0.5)
    validation_fraction: float = Field(gt=0, lt=0.5)
    min_history: int = Field(ge=3)

    @model_validator(mode="after")
    def validate_primary(self) -> "SplitConfig":
        """Garante que o split principal está entre os executados."""
        if self.primary not in self.strategies:
            raise ValueError("split.primary deve estar em split.strategies")
        return self


class EvaluationConfig(StrictModel):
    """Parâmetros da avaliação offline."""

    k_values: list[int] = Field(min_length=1)
    primary_k: int = Field(gt=0)
    n_bootstrap: int = Field(gt=0)
    confidence_level: float = Field(gt=0, lt=1)
    batch_size: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_primary_k(self) -> "EvaluationConfig":
        """Garante que o k principal está na lista de k."""
        if self.primary_k not in self.k_values or min(self.k_values) <= 0:
            raise ValueError("evaluation.primary_k deve estar em k_values, todos positivos")
        return self


class ColdStartConfig(StrictModel):
    """Parâmetros da simulação de usuários novos."""

    history_sizes: list[int] = Field(min_length=1)
    user_fraction: float = Field(gt=0, le=1)


class ExperimentConfig(StrictModel):
    """Rastreamento no MLflow."""

    name: str
    tracking_uri: str


class PathsConfig(StrictModel):
    """Diretórios, relativos à raiz do projeto."""

    bronze: Path
    silver: Path
    gold: Path
    reports: Path


class Settings(StrictModel):
    """Configuração completa do projeto."""

    version: str
    seed: int
    dataset: DatasetConfig
    feedback: FeedbackConfig
    split: SplitConfig
    evaluation: EvaluationConfig
    cold_start: ColdStartConfig
    experiment: ExperimentConfig
    paths: PathsConfig
    models: dict[str, dict[str, list[int | float | str]]]
    root_dir: Path = ROOT


def load_settings(
    config_dir: Path = ROOT / "configs",
    root_dir: Path = ROOT,
    dataset_name: str | None = None,
) -> Settings:
    """Lê os YAML, aplica variáveis de ambiente e CLI e valida o resultado.

    Parameters
    ----------
    config_dir : Path, optional
        Diretório dos YAML, by default ``configs/``.
    root_dir : Path, optional
        Raiz usada para resolver caminhos relativos, by default a raiz do repositório.
    dataset_name : str | None, optional
        Sobrescreve ``dataset.name`` (vem da CLI), by default None.

    Returns
    -------
    Settings
        Configuração validada, com caminhos absolutos.

    Raises
    ------
    FileNotFoundError
        Se algum YAML não existir.
    pydantic.ValidationError
        Se houver chave desconhecida ou valor inválido.

    Examples
    --------
    >>> settings = load_settings(dataset_name="ml-1m")
    """
    load_dotenv(root_dir / ".env")
    raw: dict[str, Any] = {}
    for name in CONFIG_FILES:
        raw |= yaml.safe_load((config_dir / name).read_text(encoding="utf-8"))
    if uri := os.getenv("MLFLOW_TRACKING_URI"):
        raw["experiment"]["tracking_uri"] = uri
    if dataset_name is not None:
        raw["dataset"]["name"] = dataset_name
    raw["paths"] = {key: root_dir / value for key, value in raw["paths"].items()}
    return Settings(**raw, root_dir=root_dir)
