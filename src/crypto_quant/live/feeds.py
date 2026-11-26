"""Pluggable market data feeds for Strategy v1 paper & live trading (P2).

Two implementations share the same contract (returning closed 1h klines + funding):
  - ``BinanceLiveFeed``: pulls live USDT-M perpetual data via REST (supports HTTPS_PROXY & custom base_url).
  - ``LakeReplayFeed`` : reads from local/Drive Parquet lake for deterministic historical replay.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

from crypto_quant.data.universe import is_crypto_symbol


class BinanceLiveFeed:
    """Binance USDT-M perpetual REST adapter with strict closed-bar filtering."""

    def __init__(
        self,
        base_url: str | None = None,
        proxy: str | None = None,
        timeout_s: float = 20.0,
        retries: int = 3,
        workers: int = 8,
    ) -> None:
        self.base_url = (base_url or os.environ.get("CQ_BINANCE_FAPI_URL") or "https://fapi.binance.com").rstrip("/")
        self.proxy = proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        self.retries = retries
        self.workers = workers
        self._client = httpx.Client(base_url=self.base_url, proxy=self.proxy, timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BinanceLiveFeed:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get_json(self, path: str, params: dict | None = None):
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = self._client.get(path, params=params)
                if r.status_code == 451:
                    raise RuntimeError(
                        "HTTP 451 geo-blocked by Binance fapi. Run from a non-restricted region "
                        "or set HTTPS_PROXY / CQ_BINANCE_FAPI_URL."
                    )
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last_err = e
                if "HTTP 451" in str(e):
                    raise
                time.sleep(min(1.5 * (2**attempt), 10.0))
        raise RuntimeError(f"GET {path} failed: {last_err}")

    def list_active_symbols(self, pure_crypto: bool = True) -> list[str]:
        """Fetch currently TRADING USDT-M perpetuals from ``/fapi/v1/exchangeInfo``."""
        info = self._get_json("/fapi/v1/exchangeInfo")
        syms = []
        for s in info.get("symbols", []):
            if s.get("contractType") != "PERPETUAL" or s.get("quoteAsset") != "USDT" or s.get("status") != "TRADING":
                continue
            sym = s["symbol"]
            if pure_crypto and not is_crypto_symbol(sym):
                continue
            syms.append(sym)
        return sorted(syms)

    def top_liquidity_candidates(self, pure_crypto: bool = True, limit: int = 90) -> list[str]:
        """Pre-filter active symbols by 24h quote volume to avoid downloading 500+ illiquid tails."""
        active = set(self.list_active_symbols(pure_crypto=pure_crypto))
        tickers = self._get_json("/fapi/v1/ticker/24hr")
        ranked = [
            (t["symbol"], float(t.get("quoteVolume", 0.0)))
            for t in tickers
            if t.get("symbol") in active
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        out = [s for s, _ in ranked[:limit]]
        if "BTCUSDT" in active and "BTCUSDT" not in out:
            out.append("BTCUSDT")
        return sorted(out)

    def fetch_klines_1h(self, symbol: str, lookback_hours: int = 800, now_utc: datetime | None = None) -> pl.DataFrame:
        """Fetch strictly CLOSED 1h klines covering ``lookback_hours`` ending before ``now_utc``."""
        now = now_utc or datetime.now(UTC)
        now_ms = int(now.timestamp() * 1000)
        start_ms = int((now - timedelta(hours=lookback_hours + 2)).timestamp() * 1000)
        raw = self._get_json(
            "/fapi/v1/klines",
            params={"symbol": symbol, "interval": "1h", "startTime": start_ms, "limit": min(lookback_hours + 4, 1500)},
        )
        rows = []
        for k in raw:
            close_time = int(k[6])
            if close_time >= now_ms:  # strictly drop currently open/incomplete bar
                continue
            rows.append({
                "symbol": symbol,
                "ts": int(k[0]),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "quote_volume": float(k[7]),
                "trades": int(k[8]),
                "taker_buy_quote_volume": float(k[10]),
            })
        if not rows:
            return pl.DataFrame()
        return (
            pl.DataFrame(rows)
            .with_columns(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC"))
            .unique("ts", keep="last")
            .sort("ts")
        )

    def fetch_funding(self, symbol: str, lookback_hours: int = 800, now_utc: datetime | None = None) -> pl.DataFrame:
        now = now_utc or datetime.now(UTC)
        start_ms = int((now - timedelta(hours=lookback_hours + 24)).timestamp() * 1000)
        raw = self._get_json(
            "/fapi/v1/fundingRate",
            params={"symbol": symbol, "startTime": start_ms, "limit": 1000},
        )
        if not raw:
            return pl.DataFrame(
                schema={"symbol": pl.Utf8, "ts": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64}
            )
        rows = [
            {"symbol": symbol, "ts": int(x["fundingTime"]), "funding_rate": float(x["fundingRate"])}
            for x in raw
            if int(x["fundingTime"]) <= int(now.timestamp() * 1000)
        ]
        if not rows:
            return pl.DataFrame(
                schema={"symbol": pl.Utf8, "ts": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64}
            )
        return (
            pl.DataFrame(rows)
            .with_columns(pl.from_epoch("ts", time_unit="ms").dt.round("1s").dt.replace_time_zone("UTC"))
            .unique("ts", keep="last")
            .sort("ts")
        )

    def fetch_snapshot(
        self,
        lookback_hours: int = 800,
        pure_crypto: bool = True,
        candidate_limit: int = 90,
        now_utc: datetime | None = None,
    ) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
        """Download closed 1h klines + funding for top-liquidity pure-crypto candidates concurrently."""
        now = now_utc or datetime.now(UTC)
        syms = self.top_liquidity_candidates(pure_crypto=pure_crypto, limit=candidate_limit)
        klines: dict[str, pl.DataFrame] = {}
        funding: dict[str, pl.DataFrame] = {}

        def _one(s: str) -> tuple[str, pl.DataFrame, pl.DataFrame]:
            return s, self.fetch_klines_1h(s, lookback_hours, now), self.fetch_funding(s, lookback_hours, now)

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(_one, s) for s in syms]
            for fut in as_completed(futs):
                s, kl, fn = fut.result()
                if kl.height >= 48:
                    klines[s] = kl
                    funding[s] = fn
        return klines, funding


class LakeReplayFeed:
    """Deterministic historical feed backed by local/Drive Parquet files (for replay & testing)."""

    def __init__(self, raw_dir: Path, pure_crypto: bool = True) -> None:
        self.raw_dir = Path(raw_dir)
        self.pure_crypto = pure_crypto

    def symbols(self) -> list[str]:
        kdir = self.raw_dir / "klines_1h"
        syms = [p.stem for p in sorted(kdir.glob("*.parquet"))]
        return [s for s in syms if not self.pure_crypto or is_crypto_symbol(s)]

    def load_symbol(self, symbol: str) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        kl = pl.read_parquet(self.raw_dir / "klines_1h" / f"{symbol}.parquet")
        ff = self.raw_dir / "funding" / f"{symbol}.parquet"
        fn = pl.read_parquet(ff) if ff.exists() else None
        return kl, fn


def _vision_periods(start_d, end_d, last_monthly: str) -> tuple[list[str], list[str]]:
    """Split ``[start_d, end_d]`` into monthly zip periods (``<= last_monthly``) and daily zip periods."""
    months: list[str] = []
    days: list[str] = []
    cur = start_d
    seen_m: set[str] = set()
    while cur <= end_d:
        m = cur.strftime("%Y-%m")
        if m <= last_monthly:
            if m not in seen_m:
                months.append(m)
                seen_m.add(m)
        else:
            days.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return months, days


class BinanceVisionFeed:
    """Zero-proxy T+1 market feed reading official public zips from ``data.binance.vision``.

    Works from any region (no HTTP 451 geo-block). Fetches only the needed monthly + recent daily
    zips directly by URL (avoiding per-symbol S3 XML listings) so 100+ symbols refresh in ~20s.
    """

    BASE_URL = "https://data.binance.vision"

    def __init__(self, timeout_s: float = 20.0, workers: int = 24) -> None:
        self.workers = workers
        self._client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=workers + 8, max_keepalive_connections=workers),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BinanceVisionFeed:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def latest_periods(self) -> tuple[datetime, str, str]:
        """Return ``(latest_complete_day_utc, last_kline_monthly_ym, last_funding_monthly_ym)``."""
        from crypto_quant.data.binance_vision import BinanceVision
        from crypto_quant.data.download import file_period

        bv = BinanceVision()
        try:
            d_zips = bv.list_zips("data/futures/um/daily/klines/BTCUSDT/1h/")
            m_zips = bv.list_zips("data/futures/um/monthly/klines/BTCUSDT/1h/")
            f_zips = bv.list_zips("data/futures/um/monthly/fundingRate/BTCUSDT/")
        finally:
            bv.close()
        if not d_zips:
            raise RuntimeError("no BTCUSDT daily 1h klines found on data.binance.vision")
        latest_d_str = max(file_period(z) for z in d_zips)
        latest_dt = datetime.strptime(latest_d_str, "%Y-%m-%d").replace(tzinfo=UTC)
        last_m = max((file_period(z) for z in m_zips), default="")
        last_f = max((file_period(z) for z in f_zips), default="")
        return latest_dt, last_m, last_f

    def _download_csv_from_zip(self, rel_path: str) -> bytes | None:
        import io
        import zipfile

        for attempt in range(3):
            try:
                r = self._client.get(f"/{rel_path.lstrip('/')}")
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    members = [n for n in zf.namelist() if n.endswith(".csv")]
                    return zf.read(members[0]) if members else None
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(0.5 * (2**attempt))
        return None

    def fetch_window(
        self,
        symbols: list[str],
        start_dt: datetime,
        end_dt: datetime,
        last_kline_month: str,
        last_funding_month: str,
    ) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
        """Download closed 1h klines + available monthly funding for ``symbols`` over ``[start_dt, end_dt]``."""
        from crypto_quant.data.parsers import parse_funding, parse_klines

        months, days = _vision_periods(start_dt.date(), end_dt.date(), last_kline_month)
        # Funding months covering [start_dt, end_dt] that have been published
        f_months: list[str] = []
        cur = start_dt.date().replace(day=1)
        while cur <= end_dt.date():
            ym = cur.strftime("%Y-%m")
            if ym <= last_funding_month:
                f_months.append(ym)
            cur = (cur + timedelta(days=32)).replace(day=1)

        def _fetch_sym(sym: str) -> tuple[str, pl.DataFrame, pl.DataFrame]:
            k_frames: list[pl.DataFrame] = []
            for m in months:
                raw = self._download_csv_from_zip(f"data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip")
                if raw:
                    k_frames.append(parse_klines(raw, sym))
            for d in days:
                raw = self._download_csv_from_zip(f"data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{d}.zip")
                if raw:
                    k_frames.append(parse_klines(raw, sym))
            f_frames: list[pl.DataFrame] = []
            for fm in f_months:
                rel = f"data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{fm}.zip"
                raw = self._download_csv_from_zip(rel)
                if raw:
                    f_frames.append(parse_funding(raw, sym))

            end_cut = end_dt.replace(hour=23, minute=0, second=0, microsecond=0)
            if k_frames:
                kl = (
                    pl.concat(k_frames, how="vertical_relaxed")
                    .unique("ts", keep="last")
                    .sort("ts")
                    .filter((pl.col("ts") >= start_dt) & (pl.col("ts") <= end_cut))
                )
            else:
                kl = pl.DataFrame()
            if f_frames:
                fn = pl.concat(f_frames, how="vertical_relaxed").unique("ts", keep="last").sort("ts")
            else:
                fn = pl.DataFrame(
                    schema={"symbol": pl.Utf8, "ts": pl.Datetime("ms", "UTC"), "funding_rate": pl.Float64}
                )
            return sym, kl, fn

        kl_map: dict[str, pl.DataFrame] = {}
        fn_map: dict[str, pl.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(_fetch_sym, s) for s in symbols]
            for fut in as_completed(futs):
                sym, kl, fn = fut.result()
                if kl.height >= 48:
                    kl_map[sym] = kl
                    fn_map[sym] = fn
        return kl_map, fn_map

    def fetch_metrics_window(
        self,
        symbols: list[str],
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict[str, pl.DataFrame]:
        """Download daily OI & Long/Short metrics zips from ``data.binance.vision`` aggregated to 1h."""
        from crypto_quant.data.parsers import parse_metrics_1h

        empty_schema = {
            "symbol": pl.Utf8,
            "ts": pl.Datetime("ms", "UTC"),
            "oi_value_usd": pl.Float64,
            "top_ls_pos": pl.Float64,
            "global_ls_count": pl.Float64,
            "taker_ls_vol_ratio": pl.Float64,
        }
        days: list[str] = []
        cur = start_dt.date()
        end_d = end_dt.date()
        while cur <= end_d:
            days.append(cur.strftime("%Y-%m-%d"))
            cur += timedelta(days=1)

        end_cut = end_dt.replace(hour=23, minute=0, second=0, microsecond=0)

        def _fetch_sym(sym: str) -> tuple[str, pl.DataFrame]:
            frames: list[pl.DataFrame] = []
            for d in days:
                raw = self._download_csv_from_zip(f"data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip")
                if raw:
                    df = parse_metrics_1h(raw, sym)
                    if df.height > 0:
                        frames.append(df)
            if not frames:
                return sym, pl.DataFrame(schema=empty_schema)
            mt = (
                pl.concat(frames, how="vertical_relaxed")
                .unique("ts", keep="last")
                .sort("ts")
                .filter((pl.col("ts") >= start_dt) & (pl.col("ts") <= end_cut))
            )
            return sym, mt

        mt_map: dict[str, pl.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(_fetch_sym, s) for s in symbols]
            for fut in as_completed(futs):
                sym, mt = fut.result()
                mt_map[sym] = mt
        return mt_map
