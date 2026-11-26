"""Minimal client for the public Binance historical data repository (data.binance.vision).

The bucket is listed via its S3 endpoint (no API key, no geo-blocking) and files are
downloaded from the CDN. Every zip ships with a ``.CHECKSUM`` file (sha256).
"""

from __future__ import annotations

import hashlib
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import httpx

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD_URL = "https://data.binance.vision/"
_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


@dataclass(frozen=True)
class RemoteFile:
    key: str
    size: int

    @property
    def name(self) -> str:
        return self.key.rsplit("/", 1)[-1]


class BinanceVision:
    def __init__(self, timeout_s: float = 60.0, retries: int = 4):
        self.retries = retries
        self.client = httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            headers={"User-Agent": "crypto-quant/0.1"},
        )

    def close(self) -> None:
        self.client.close()

    # ------------------------------------------------------------------ http
    def _get(self, url: str, **kw) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = self.client.get(url, **kw)
                if r.status_code == 404:
                    return r
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                return r
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last = e
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"GET failed after retries: {url}") from last

    # --------------------------------------------------------------- listing
    def list_prefix(self, prefix: str) -> tuple[list[str], list[RemoteFile]]:
        """Return (sub-directories, files) directly under ``prefix`` (handles pagination)."""
        dirs: list[str] = []
        files: list[RemoteFile] = []
        marker = ""
        while True:
            r = self._get(LIST_URL, params={"delimiter": "/", "prefix": prefix, "marker": marker})
            root = ET.fromstring(r.content)
            page_last = ""
            for cp in root.findall("s3:CommonPrefixes", _NS):
                p = cp.findtext("s3:Prefix", default="", namespaces=_NS)
                dirs.append(p)
                page_last = max(page_last, p)
            for c in root.findall("s3:Contents", _NS):
                key = c.findtext("s3:Key", default="", namespaces=_NS)
                size = int(c.findtext("s3:Size", default="0", namespaces=_NS))
                files.append(RemoteFile(key, size))
                page_last = max(page_last, key)
            if root.findtext("s3:IsTruncated", default="false", namespaces=_NS) != "true":
                break
            marker = root.findtext("s3:NextMarker", default="", namespaces=_NS) or page_last
        return dirs, files

    def list_zips(self, prefix: str) -> list[RemoteFile]:
        _, files = self.list_prefix(prefix)
        return sorted((f for f in files if f.key.endswith(".zip")), key=lambda f: f.key)

    # -------------------------------------------------------------- download
    def fetch(self, f: RemoteFile, cache_dir: Path, verify: bool = True) -> Path | None:
        """Download ``f`` into the local cache (skipped if already present). Returns path."""
        dest = cache_dir / f.key
        if dest.exists() and dest.stat().st_size == f.size:
            return dest
        r = self._get(DOWNLOAD_URL + f.key)
        if r.status_code == 404:
            return None
        content = r.content
        if verify:
            cr = self._get(DOWNLOAD_URL + f.key + ".CHECKSUM")
            if cr.status_code != 404:
                expected = cr.text.split()[0].strip().lower()
                actual = hashlib.sha256(content).hexdigest()
                if expected != actual:
                    raise ValueError(f"checksum mismatch for {f.key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(content)
        tmp.replace(dest)
        return dest
