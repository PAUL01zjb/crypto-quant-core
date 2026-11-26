from datetime import UTC, datetime
from pathlib import Path

import pytest

from crypto_quant import config
from crypto_quant.data.binance_vision import RemoteFile
from crypto_quant.data.download import incremental_files


def test_lake_root_local_default(monkeypatch):
    for k in ("CQ_LAKE_ROOT", "COLAB_RELEASE_TAG", "COLAB_GPU"):
        monkeypatch.delenv(k, raising=False)
    assert config.resolve_lake_root("auto") == Path("./lake")
    assert config.resolve_cache_root("auto", Path("./lake")) == Path("./lake/_cache")


def test_lake_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CQ_LAKE_ROOT", str(tmp_path))
    assert config.resolve_lake_root("auto") == tmp_path


def test_colab_uses_drive(monkeypatch, tmp_path):
    monkeypatch.delenv("CQ_LAKE_ROOT", raising=False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    monkeypatch.setattr(config, "DRIVE_MOUNT", tmp_path)
    with pytest.raises(RuntimeError, match="not mounted"):
        config.resolve_lake_root("auto")
    (tmp_path / "MyDrive").mkdir()
    monkeypatch.setattr(config, "DRIVE_QUANT_ROOT", tmp_path / "MyDrive" / "quant")
    assert config.resolve_lake_root("auto") == tmp_path / "MyDrive" / "quant" / "lake"
    assert config.resolve_cache_root("auto", Path("x")) == config.COLAB_LOCAL_CACHE


def test_incremental_files():
    files = [RemoteFile(f"x/S-1h-{p}.zip", 1) for p in
             ["2021-12", "2022-01", "2022-02", "2022-03", "2022-04-01", "2022-04-02", "2022-04-03"]]
    first = datetime(2022, 1, 1, tzinfo=UTC)
    last = datetime(2022, 4, 2, 23, tzinfo=UTC)
    names = [f.name for f in incremental_files(files, first, last)]
    assert names == ["S-1h-2021-12.zip", "S-1h-2022-04-02.zip", "S-1h-2022-04-03.zip"]
