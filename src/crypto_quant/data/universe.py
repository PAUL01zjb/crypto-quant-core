"""Universe filtering helpers (pure-crypto symbol classification).

Binance USDT-M perpetuals added traditional equity, ETF, and commodity mapped contracts
(e.g. XAUUSDT, XAGUSDT, NVDAUSDT, SOXLUSDT, CLUSDT). Mixing them into a crypto
cross-section contaminates relative-value signals, so we exclude known non-crypto
tickers by default.
"""

from __future__ import annotations

import polars as pl

# Known non-crypto TradFi / equity / ETF / commodity / FX perpetuals on Binance UM
NON_CRYPTO_SYMBOLS: frozenset[str] = frozenset({
    # Precious metals & commodities
    "XAUUSDT", "XAUTUSDT", "XAGUSDT", "XPTUSDT", "XPDUSDT", "PAXGUSDT",
    "CLUSDT", "BZUSDT", "NGUSDT", "NATGASUSDT", "HGUSDT", "COPPERUSDT",
    # US / global equities, ETFs & pre-IPO mapped perpetuals
    "NVDAUSDT", "TSLAUSDT", "AAPLUSDT", "AMZNUSDT", "GOOGLUSDT", "GOOGUSDT",
    "METAUSDT", "MSFTUSDT", "MSTRUSDT", "COINUSDT", "AMDUSDT", "INTCUSDT", "PLTRUSDT",
    "MUUSDT", "SNDKUSDT", "NFLXUSDT", "ORCLUSDT", "AVGOUSDT", "TSMUSDT", "ASMLUSDT",
    "SOXLUSDT", "SOXSUSDT", "SPYUSDT", "QQQUSDT", "TQQQUSDT", "SQQQUSDT", "IWMUSDT",
    "SPCXUSDT", "KORUUSDT", "SKHYNIXUSDT", "SKHYUSDT", "BABAUSDT", "HOODUSDT", "CRCLUSDT",
    "SAMSUNGUSDT", "SAMSUNGEMUSDT", "CSOPSAMSUNG2LUSDT", "NBISUSDT", "EWYUSDT", "DRAMUSDT",
    "MUUUSDT", "MRVLUSDT", "LITEUSDT", "CRWVUSDT", "SNXXUSDT", "AMDLUSDT", "ARTYUSDT",
    "CCJUSDT", "ETNUSDT", "IBITUSDT", "IGVUSDT", "JNJUSDT", "NIOUSDT", "SOXXUSDT",
    "AAOIUSDT", "ARMUSDT", "BYDUSDT", "DKNGUSDT", "INTWUSDT", "ZHONGJIUSDT",
    "ANTHROPICUSDT", "OPENAIUSDT", "UNITREEUSDT", "CBRSUSDT",
    # FX / stablecoin pairs
    "EURUSDT", "GBPUSDT", "JPYUSDT", "AUDUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT", "TUSDUSDT",
})


def is_crypto_symbol(symbol: str, extra_exclude: set[str] | frozenset[str] = frozenset()) -> bool:
    s = symbol.upper()
    return s not in NON_CRYPTO_SYMBOLS and s not in extra_exclude


def filter_crypto_universe(
    df: pl.DataFrame,
    extra_exclude: set[str] | frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """Filter a DataFrame with a ``symbol`` column to pure-crypto perpetuals."""
    banned = list(NON_CRYPTO_SYMBOLS | set(extra_exclude))
    return df.filter(~pl.col("symbol").is_in(banned))
