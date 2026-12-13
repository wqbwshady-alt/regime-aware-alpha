#!/usr/bin/env python3
"""
Stage 1: Download and align market data for HMM regime research.

Tickers:
  - SPY  : S&P 500 ETF (core equity)
  - ^VIX : CBOE Volatility Index (sentiment feature)
  - XLV  : Health Care Select Sector SPDR (defensive rotation)
  - SHY  : iShares 1-3 Year Treasury Bond ETF (safe haven; longer history than SGOV)

Price field: dividend/split-adjusted close ("Adj Close" / yfinance adjusted).

Primary: yfinance. Fallback: HerdingAI/stock-price-returns daily_prices.parquet
(public GitHub mirror of yfinance pulls) when Yahoo rate-limits this host.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = DATA_DIR / "market_data.csv"
META_TXT = DATA_DIR / "download_meta.txt"

TICKERS = ["SPY", "^VIX", "XLV", "SHY"]
START = "2000-01-01"
END = "2026-12-01"
PARQUET_URL = (
    "https://github.com/HerdingAI/stock-price-returns/raw/main/output/daily_prices.parquet"
)
PARQUET_PATH = RAW_DIR / "daily_prices.parquet"


def try_yfinance() -> pd.DataFrame | None:
    try:
        import yfinance as yf
        from curl_cffi import requests as creq

        session = creq.Session(impersonate="chrome124")
        frames = {}
        for t in TICKERS:
            ticker = yf.Ticker(t, session=session)
            df = ticker.history(start=START, end=END, auto_adjust=False)
            if df is None or df.empty:
                print(f"yfinance empty for {t}")
                return None
            if "Adj Close" in df.columns:
                s = df["Adj Close"].astype(float)
                field = "Adj Close"
            else:
                s = df["Close"].astype(float)
                field = "Close"
            col = "VIX" if t in ("^VIX", "VIX") else t
            frames[col] = s
            print(f"yfinance {t}: n={len(s)} field={field}")
            time.sleep(1.0)
        out = pd.DataFrame(frames)
        out.index = pd.to_datetime(out.index).tz_localize(None)
        out.attrs["source"] = "yfinance"
        out.attrs["price_field"] = "Adj Close (auto_adjust=False)"
        return out.sort_index()
    except Exception as e:  # noqa: BLE001
        print(f"yfinance failed: {e}")
        return None


def load_parquet_fallback() -> pd.DataFrame:
    import urllib.request

    if not PARQUET_PATH.exists():
        print(f"Downloading fallback parquet from {PARQUET_URL}")
        req = urllib.request.Request(PARQUET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(PARQUET_PATH, "wb") as f:
            f.write(resp.read())
    prices = pd.read_parquet(PARQUET_PATH)
    cols = {"SPY": "SPY", "^VIX": "VIX", "XLV": "XLV", "SHY": "SHY"}
    missing = [k for k in cols if k not in prices.columns]
    if missing:
        raise KeyError(f"Parquet missing columns: {missing}")
    out = prices[list(cols.keys())].copy()
    out.columns = list(cols.values())
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index().loc[START:END]
    # END is inclusive calendar bound for loc slice to day before if needed;
    # keep all dates < END if present as timestamp date
    out = out.loc[out.index < pd.Timestamp(END)]
    out.attrs["source"] = "HerdingAI/stock-price-returns parquet (yfinance-origin mirror)"
    out.attrs["price_field"] = "adjusted close (mirror of yfinance Adj Close)"
    return out


def main() -> None:
    print(f"Fetching {TICKERS} {START} -> {END}")
    prices = try_yfinance()
    if prices is None:
        prices = load_parquet_fallback()

    source = prices.attrs.get("source", "unknown")
    field = prices.attrs.get("price_field", "unknown")
    print(f"Source={source} field={field}")
    print("NA before align:", prices.isna().sum().to_dict())
    for c in prices.columns:
        s = prices[c].dropna()
        print(f"  {c}: {s.index.min().date()} -> {s.index.max().date()} n={len(s)}")

    aligned = prices.dropna(how="any")[["SPY", "VIX", "XLV", "SHY"]]
    # If the primary/fallback download stops before 2026-12-01, append the
    # cached dividend-adjusted extension (Nasdaq closes + published dividends,
    # CBOE VIX) saved in data/extension_after_20260717.csv.
    ext_path = DATA_DIR / "extension_after_20260717.csv"
    if ext_path.exists() and aligned.index.max() < pd.Timestamp("2026-12-01"):
        ext = pd.read_csv(ext_path, parse_dates=["Date"]).set_index("Date")
        ext = ext.loc[ext.index > aligned.index.max()]
        ext = ext.loc[ext.index <= pd.Timestamp(END)]
        if len(ext):
            aligned = pd.concat([aligned, ext[["SPY", "VIX", "XLV", "SHY"]]])
            source = source + " + extension after 2026-07-17 (Nasdaq ETF closes with cash dividends added back; CBOE VIX close)"
    aligned.to_csv(OUT_CSV, index_label="Date")

    meta = [
        f"tickers={TICKERS}",
        f"requested_start={START}",
        f"requested_end={END}",
        f"price_field={field}",
        f"download_method={source}",
        f"actual_start={aligned.index.min().date()}",
        f"actual_end={aligned.index.max().date()}",
        f"n_rows={len(aligned)}",
        f"na_counts_before_align={prices.isna().sum().to_dict()}",
        "note=SHY listed 2002-07; intersection cannot start in 2000. VIX adj==close.",
    ]
    META_TXT.write_text("\n".join(meta) + "\n", encoding="utf-8")
    print("\n".join(meta))
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
