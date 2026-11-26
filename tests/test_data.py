from datetime import UTC, datetime

import polars as pl

from crypto_quant.data.binance_vision import RemoteFile
from crypto_quant.data.download import select_files
from crypto_quant.data.parsers import parse_funding, parse_klines, parse_metrics
from crypto_quant.data.quality import kline_quality

ROW1 = b"1577836800000,7189.43,7190.52,7170.15,7171.55,2449.049,1577840399999,17576424.4,3688,996.1,7149370.7,0\n"
ROW2 = b"1577840400000,7171.43,7225,7171.10,7210.24,3865.038,1577843999999,27838046.0,6635,2340.8,16860294.0,0\n"
HEADER = (b"open_time,open,high,low,close,volume,close_time,quote_volume,count,"
          b"taker_buy_volume,taker_buy_quote_volume,ignore\n")


def test_parse_klines_with_and_without_header():
    a = parse_klines(ROW1 + ROW2, "BTCUSDT")
    b = parse_klines(HEADER + ROW1 + ROW2, "BTCUSDT")
    assert a.equals(b)
    assert a.height == 2
    assert a["ts"][0] == datetime(2020, 1, 1, tzinfo=UTC)
    assert a["close"][1] == 7210.24


def test_parse_klines_microseconds():
    us = ROW1.replace(b"1577836800000,", b"1577836800000000,", 1)
    assert parse_klines(us, "X")["ts"][0] == datetime(2020, 1, 1, tzinfo=UTC)


def test_parse_funding_rounds_jitter():
    data = b"calc_time,funding_interval_hours,last_funding_rate\n1748736000001,8,-0.00000582\n"
    df = parse_funding(data, "BTCUSDT")
    assert df["ts"][0] == datetime(2025, 6, 1, tzinfo=UTC)
    assert df["funding_rate"][0] == -0.00000582


def test_parse_metrics():
    data = (b"create_time,symbol,sum_open_interest,sum_open_interest_value,"
            b"count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
            b"count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
            b"2025-06-01 00:05:00,BTCUSDT,83584.79,8734318426.22,1.23,1.56,1.18,1.16\n")
    df = parse_metrics(data, "BTCUSDT")
    assert df["ts"][0] == datetime(2025, 6, 1, 0, 5, tzinfo=UTC)
    assert df["sum_open_interest"][0] == 83584.79


def _rf(name: str) -> RemoteFile:
    return RemoteFile(f"x/{name}", 1)


def test_select_files_monthly_then_daily():
    monthly = [_rf("S-1h-2021-12.zip"), _rf("S-1h-2022-01.zip"), _rf("S-1h-2022-02.zip")]
    daily = [_rf("S-1h-2022-02-28.zip"), _rf("S-1h-2022-03-01.zip"), _rf("S-1h-2022-03-02.zip")]
    names = [f.name for f in select_files(monthly, daily, "2022-01")]
    assert names == ["S-1h-2022-01.zip", "S-1h-2022-02.zip",
                     "S-1h-2022-03-01.zip", "S-1h-2022-03-02.zip"]


def test_select_files_daily_only():
    daily = [_rf("S-metrics-2021-12-31.zip"), _rf("S-metrics-2022-01-01.zip")]
    assert [f.name for f in select_files([], daily, "2022-01")] == ["S-metrics-2022-01-01.zip"]


def test_kline_quality_detects_gap_and_spike():
    ts = pl.datetime_range(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, 9, tzinfo=UTC),
                           "1h", eager=True)
    df = pl.DataFrame({"symbol": "A", "ts": ts, "open": 100.0, "high": 101.0, "low": 99.0,
                       "close": 100.0, "volume": 1.0, "quote_volume": 100.0})
    df = df.with_columns(high=pl.when(pl.int_range(pl.len()) == 3).then(150.0).otherwise("high"))
    df = df.filter(pl.int_range(pl.len()) != 5)  # drop one bar -> gap
    q = kline_quality(df.lazy()).row(0, named=True)
    assert q["rows"] == 9 and q["expected"] == 10 and q["missing"] == 1
    assert q["max_gap_h"] == 2
    assert q["spike_wick"] == 1
    assert q["bad_ohlc"] == 0
