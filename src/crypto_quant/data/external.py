"""External macro & crypto liquidity data downloader (P2-C, zero coupling to frozen Strategy v1).

Downloads free, official, no-API-key daily time series into ``{lake_root}/raw/external/``:
  1) ``macro_fred.parquet``  : FRED DGS10, DGS2, DTWEXBGS (broad DXY), VIXCLS, NASDAQCOM, SP500,
                               SOFR, WALCL (Fed balance sheet), BAMLH0A0HYM2 (HY credit OAS).
  2) ``stablecoins.parquet`` : DefiLlama global stablecoin circulating supply (peggedUSD).
  3) ``fear_greed.parquet``  : Alternative.me Crypto Fear & Greed Index.
  4) ``external_daily.parquet``: Strictly causal unified UTC daily feature table (TradFi/FRED
                                 series shifted by +1 calendar day to respect US close publication
                                 lag before 00:00 UTC crypto rebalancing).

Usage::

    CQ_LAKE_ROOT=/tmp/cq_lake uv run cq-external
"""

from __future__ import annotations

import argparse
import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

from crypto_quant.config import load_data_cfg

FRED_SERIES: dict[str, str] = {
    "DGS10": "us10y",
    "DGS2": "us2y",
    "DTWEXBGS": "dxy_broad",
    "VIXCLS": "vix",
    "NASDAQCOM": "nasdaq",
    "SP500": "sp500",
    "SOFR": "sofr",
    "WALCL": "fed_assets_m",
    "BAMLH0A0HYM2": "hy_oas",
}


def parse_fred_csv(raw_csv: str, series_id: str, col_name: str) -> pl.DataFrame:
    """Parse a FRED ``fredgraph.csv`` response into ``(date, {col_name})`` with missing '.' -> null."""
    df = pl.read_csv(io.StringIO(raw_csv), infer_schema_length=0)
    date_col = df.columns[0]
    val_col = df.columns[1] if len(df.columns) > 1 else series_id
    return (
        df.select(
            pl.col(date_col).str.to_date("%Y-%m-%d").alias("date"),
            pl.when(pl.col(val_col).is_in(["", ".", "NA", "NaN"]))
            .then(None)
            .otherwise(pl.col(val_col))
            .cast(pl.Float64, strict=False)
            .alias(col_name),
        )
        .filter(pl.col("date").is_not_null())
        .sort("date")
    )


def fetch_fred_macro(client: httpx.Client, start_date: str = "2020-01-01") -> pl.DataFrame:
    """Fetch all configured FRED series and outer-join on observation ``date``."""
    merged: pl.DataFrame | None = None
    for sid, col in FRED_SERIES.items():
        r = client.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        r.raise_for_status()
        df = parse_fred_csv(r.text, sid, col)
        merged = df if merged is None else merged.join(df, on="date", how="full", coalesce=True)
    assert merged is not None
    start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
    return (
        merged.sort("date")
        .filter(pl.col("date") >= start_d)
        .with_columns((pl.col("us10y") - pl.col("us2y")).alias("curve_10_2"))
    )


def fetch_defillama_stablecoins(client: httpx.Client, start_date: str = "2020-01-01") -> pl.DataFrame:
    """Fetch global stablecoin circulating USD supply from DefiLlama."""
    r = client.get("https://stablecoins.llama.fi/stablecoincharts/all")
    r.raise_for_status()
    rows = []
    for item in r.json():
        ts_sec = int(item["date"])
        d = datetime.fromtimestamp(ts_sec, tz=UTC).date()
        circ = item.get("totalCirculatingUSD", {}).get("peggedUSD")
        if circ is None:
            circ = item.get("totalCirculating", {}).get("peggedUSD")
        if circ is not None:
            rows.append({"date": d, "stablecoin_mcap_usd": float(circ)})
    start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
    return (
        pl.DataFrame(rows)
        .unique("date", keep="last")
        .sort("date")
        .filter(pl.col("date") >= start_d)
        .with_columns(
            (pl.col("stablecoin_mcap_usd") / pl.col("stablecoin_mcap_usd").shift(7) - 1.0).alias("stable_ret_7d"),
            (pl.col("stablecoin_mcap_usd") / pl.col("stablecoin_mcap_usd").shift(30) - 1.0).alias("stable_ret_30d"),
            (pl.col("stablecoin_mcap_usd") / pl.col("stablecoin_mcap_usd").shift(90) - 1.0).alias("stable_ret_90d"),
        )
    )


def fetch_fear_greed(client: httpx.Client, start_date: str = "2020-01-01") -> pl.DataFrame:
    """Fetch Alternative.me daily Crypto Fear & Greed Index."""
    r = client.get("https://api.alternative.me/fng/?limit=0&format=json")
    r.raise_for_status()
    rows = []
    for item in r.json().get("data", []):
        d = datetime.fromtimestamp(int(item["timestamp"]), tz=UTC).date()
        rows.append({
            "date": d,
            "fng_value": float(item["value"]),
            "fng_class": str(item.get("value_classification", "")),
        })
    start_d = datetime.strptime(start_date, "%Y-%m-%d").date()
    return pl.DataFrame(rows).unique("date", keep="last").sort("date").filter(pl.col("date") >= start_d)


def build_causal_external_daily(
    macro: pl.DataFrame,
    stable: pl.DataFrame,
    fng: pl.DataFrame,
) -> pl.DataFrame:
    """Align external daily datasets onto a continuous UTC calendar with strict publication lag.

    TradFi/FRED observations dated ``D`` close after US market close (~21:00 UTC on ``D``) and
    become safely observable for 00:00 UTC crypto rebalancing on ``D + 1`` (weekly Fed balance
    sheet ``fed_assets_m`` is published Thursdays -> shifted +2 days to be conservative).
    """
    d_min = min(macro["date"].min(), stable["date"].min(), fng["date"].min())
    d_max = max(macro["date"].max(), stable["date"].max(), fng["date"].max())
    cal = pl.DataFrame({"date": pl.date_range(d_min, d_max + timedelta(days=2), interval="1d", eager=True)})

    # Shift TradFi daily series +1d; weekly Fed balance sheet +2d (causal availability date)
    macro_daily = macro.drop("fed_assets_m").with_columns((pl.col("date") + pl.duration(days=1)).alias("date"))
    macro_fed = macro.select(
        (pl.col("date") + pl.duration(days=2)).alias("date"),
        "fed_assets_m",
    )
    stable_avail = stable.with_columns((pl.col("date") + pl.duration(days=1)).alias("date"))
    fng_avail = fng.select("date", "fng_value")  # published at 00:00 UTC for day date

    df = (
        cal.join(macro_daily, on="date", how="left")
        .join(macro_fed, on="date", how="left")
        .join(stable_avail, on="date", how="left")
        .join(fng_avail, on="date", how="left")
        .sort("date")
    )
    # Forward-fill weekend/holiday gaps causally
    ffill_cols = [c for c in df.columns if c != "date"]
    df = df.with_columns([pl.col(c).forward_fill() for c in ffill_cols])

    # Derived regime indicators (strictly causal)
    df = df.with_columns(
        (pl.col("nasdaq") / pl.col("nasdaq").shift(20) - 1.0).alias("nasdaq_ret_20d"),
        (pl.col("dxy_broad") / pl.col("dxy_broad").shift(20) - 1.0).alias("dxy_ret_20d"),
        (pl.col("us10y") - pl.col("us10y").shift(20)).alias("us10y_chg_20d"),
        (pl.col("fed_assets_m") / pl.col("fed_assets_m").shift(28) - 1.0).alias("fed_assets_ret_28d"),
        (
            (pl.col("vix") - pl.col("vix").rolling_mean(90, min_samples=30))
            / pl.col("vix").rolling_std(90, min_samples=30).clip(lower_bound=1e-6)
        ).alias("vix_z_90d"),
        pl.col("date").cast(pl.Datetime("ms", "UTC")).alias("ts"),
    )
    return df.select("ts", "date", *[c for c in df.columns if c not in ("ts", "date")])


def sync_external(out_dir: Path, start_date: str = "2020-01-01") -> pl.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        print("[cq-external] fetching FRED macro series (9 series) ...", flush=True)
        macro = fetch_fred_macro(client, start_date=start_date)
        print(f"[cq-external] macro_fred: {macro.height:,} rows ({macro['date'].min()} -> {macro['date'].max()})")

        print("[cq-external] fetching DefiLlama stablecoin supply ...", flush=True)
        stable = fetch_defillama_stablecoins(client, start_date=start_date)
        print(f"[cq-external] stablecoins: {stable.height:,} rows ({stable['date'].min()} -> {stable['date'].max()})")

        print("[cq-external] fetching Alternative.me Fear & Greed ...", flush=True)
        fng = fetch_fear_greed(client, start_date=start_date)
        print(f"[cq-external] fear_greed: {fng.height:,} rows ({fng['date'].min()} -> {fng['date'].max()})")

    unified = build_causal_external_daily(macro, stable, fng)
    for name, df in [
        ("macro_fred.parquet", macro),
        ("stablecoins.parquet", stable),
        ("fear_greed.parquet", fng),
        ("external_daily.parquet", unified),
    ]:
        p = out_dir / name
        tmp = p.with_suffix(".parquet.tmp")
        df.write_parquet(tmp, compression="zstd")
        tmp.replace(p)
    print(f"[cq-external] saved 4 parquet files -> {out_dir.resolve()} ({unified.height:,} daily rows)", flush=True)
    return unified


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--out", type=Path, help="override output directory (default: {lake_root}/raw/external)")
    args = ap.parse_args(argv)
    cfg = load_data_cfg(args.config)
    out_dir = args.out or (cfg.lake_root / "raw" / "external")
    sync_external(out_dir, start_date=args.start)


if __name__ == "__main__":
    main()
