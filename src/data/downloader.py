"""Download idempotente do MovieLens para snapshots imutáveis em ``data/bronze``."""

import hashlib
import json
import logging
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

BASE_URL = "https://files.grouplens.org/datasets/movielens"
TERMS_URL = "https://grouplens.org/datasets/movielens/"
LICENSE_NOTE = "MovieLens usage license (GroupLens): ver README.txt dentro do zip"


def compute_file_hash(path: Path) -> str:
    """Calcula o SHA-256 de um arquivo em blocos.

    Parameters
    ----------
    path : Path
        Arquivo de entrada.

    Returns
    -------
    str
        Hash hexadecimal.

    Examples
    --------
    >>> compute_file_hash(Path("pyproject.toml"))
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_cached_snapshot(dataset_dir: Path, name: str) -> Path | None:
    """Retorna o zip do snapshot íntegro mais recente, se houver.

    Parameters
    ----------
    dataset_dir : Path
        Diretório dos snapshots do dataset.
    name : str
        Nome do dataset.

    Returns
    -------
    Path | None
        Caminho do zip cujo hash confere com o manifesto, ou None.

    Examples
    --------
    >>> load_cached_snapshot(Path("data/bronze/ml-1m"), "ml-1m")
    """
    for snapshot in sorted(dataset_dir.glob("*Z"), reverse=True):
        archive = snapshot / f"{name}.zip"
        manifest = snapshot / "manifest.json"
        if not (archive.exists() and manifest.exists()):
            continue
        expected = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
        if compute_file_hash(archive) == expected:
            return archive
        logger.warning("Hash divergente no snapshot %s; ignorando.", snapshot.name)
    return None


def write_response(client: httpx.Client, url: str, target: Path, max_attempts: int = 4) -> None:
    """Grava o corpo da resposta em disco, com backoff em erros transitórios.

    Parameters
    ----------
    client : httpx.Client
        Cliente HTTP.
    url : str
        Endereço do arquivo.
    target : Path
        Arquivo de destino.
    max_attempts : int, optional
        Número máximo de tentativas, by default 4.

    Raises
    ------
    httpx.HTTPError
        Em erro definitivo ou após esgotar as tentativas.

    Examples
    --------
    >>> write_response(httpx.Client(), "https://exemplo.org/a.zip", Path("a.zip"))
    """
    for attempt in range(1, max_attempts + 1):
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with target.open("wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
            return
        except httpx.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            permanent = status is not None and status < 500 and status != 429
            if permanent or attempt == max_attempts:
                logger.error("Falha ao baixar %s: %s", url, error)
                raise
            delay = 2 ** (attempt - 1)
            logger.warning("Tentativa %d falhou; aguardando %ds.", attempt, delay)
            time.sleep(delay)


def download_dataset(
    name: str, bronze_dir: Path, force: bool = False, client: httpx.Client | None = None
) -> Path:
    """Baixa o dataset uma única vez; reexecuções usam o cache local.

    Parameters
    ----------
    name : str
        ``ml-latest-small`` ou ``ml-1m``.
    bronze_dir : Path
        Diretório da camada bronze.
    force : bool, optional
        Cria um novo snapshot mesmo com cache válido, by default False.
    client : httpx.Client | None, optional
        Cliente HTTP (injetado nos testes), by default None.

    Returns
    -------
    Path
        Caminho do zip no snapshot.

    Raises
    ------
    RuntimeError
        Se o arquivo baixado não for um zip íntegro.

    Examples
    --------
    >>> download_dataset("ml-latest-small", Path("data/bronze"))
    """
    dataset_dir = bronze_dir / name
    if not force and (cached := load_cached_snapshot(dataset_dir, name)):
        logger.info("Usando snapshot em cache: %s", cached.parent.name)
        return cached

    url = f"{BASE_URL}/{name}.zip"
    collected_at = datetime.now(timezone.utc)
    final_dir = dataset_dir / collected_at.strftime("%Y-%m-%dT%H%M%S%fZ")
    # o relógio pode repetir o instante (Windows, ~16 ms); o snapshot anterior é imutável
    while final_dir.exists():
        collected_at += timedelta(microseconds=1)
        final_dir = dataset_dir / collected_at.strftime("%Y-%m-%dT%H%M%S%fZ")
    partial_dir = final_dir.with_name(f"{final_dir.name}.partial")
    partial_dir.mkdir(parents=True, exist_ok=False)
    archive = partial_dir / f"{name}.zip"

    http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=True)
    try:
        write_response(http, url, archive)
    finally:
        if client is None:
            http.close()

    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Arquivo baixado não é um zip válido: {archive}")
    manifest = {
        "source": name,
        "url": url,
        "collected_at": collected_at.isoformat(),
        "sha256": compute_file_hash(archive),
        "license": LICENSE_NOTE,
        "terms_url": TERMS_URL,
    }
    (partial_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    partial_dir.rename(final_dir)
    logger.info("Snapshot gravado em %s", final_dir)
    return final_dir / f"{name}.zip"
