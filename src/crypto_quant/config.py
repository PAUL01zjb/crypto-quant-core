"""Configuration loading and storage-path resolution.

Storage strategy (5 TB Google Drive is the system of record):

- **Colab**: ``lake_root: auto`` resolves to ``/content/drive/MyDrive/quant/lake`` (Drive must be
  mounted, otherwise we fail loudly instead of silently writing to the ephemeral VM disk).
  The zip download cache goes to the fast local disk ``/content/cq_cache`` because Drive's FUSE
  mount is slow with thousands of small files; incremental updates are driven by the Parquet
  files on Drive, so losing the cache between sessions is harmless.
- **Elsewhere** (laptop, GCP VM): ``auto`` resolves to ``./lake``. Set ``CQ_LAKE_ROOT`` to point
  at a Drive-for-desktop folder or any other location.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DRIVE_MOUNT = Path("/content/drive")
DRIVE_QUANT_ROOT = DRIVE_MOUNT / "MyDrive" / "quant"
COLAB_LOCAL_CACHE = Path("/content/cq_cache")


def in_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def resolve_lake_root(value: str | None) -> Path:
    env = os.environ.get("CQ_LAKE_ROOT")
    if env:
        return Path(env).expanduser()
    if value and value != "auto":
        return Path(value).expanduser()
    if in_colab():
        if not (DRIVE_MOUNT / "MyDrive").is_dir():
            raise RuntimeError(
                "Running in Colab but Google Drive is not mounted. Run:\n"
                "    from google.colab import drive; drive.mount('/content/drive')"
            )
        return DRIVE_QUANT_ROOT / "lake"
    return Path("./lake")


def resolve_cache_root(value: str | None, lake_root: Path) -> Path:
    env = os.environ.get("CQ_CACHE_ROOT")
    if env:
        return Path(env).expanduser()
    if value and value != "auto":
        return Path(value).expanduser()
    return COLAB_LOCAL_CACHE if in_colab() else lake_root / "_cache"


@dataclass
class DownloadCfg:
    workers: int = 16
    verify_checksum: bool = True
    timeout_s: float = 60.0
    retries: int = 4


@dataclass
class DataCfg:
    lake_root: Path
    cache_root: Path
    exchange: str = "binance"
    market: str = "um"
    start: str = "2022-01"
    symbols: str | list[str] = "all"
    datasets: list[str] = field(default_factory=lambda: ["klines_1h", "funding"])
    download: DownloadCfg = field(default_factory=DownloadCfg)

    @property
    def raw_dir(self) -> Path:
        return self.lake_root / "raw" / self.exchange / self.market

    @property
    def cache_dir(self) -> Path:
        return self.cache_root / "zips"

    @property
    def reports_dir(self) -> Path:
        return self.lake_root / "reports"


def load_data_cfg(path: str | Path = "configs/data.yaml") -> DataCfg:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    lake_root = resolve_lake_root(raw.get("lake_root", "auto"))
    return DataCfg(
        lake_root=lake_root,
        cache_root=resolve_cache_root(raw.get("cache_root", "auto"), lake_root),
        exchange=raw.get("exchange", "binance"),
        market=raw.get("market", "um"),
        start=str(raw.get("start", "2022-01")),
        symbols=raw.get("symbols", "all"),
        datasets=list(raw.get("datasets", ["klines_1h", "funding"])),
        download=DownloadCfg(**(raw.get("download") or {})),
    )
