#!/usr/bin/env python3
"""
Stage 2: Orthogonal feature construction with no look-ahead, and IS/OOS split.

Features (all causal / lag-safe at close-of-day t):
  - ret     : SPY daily log return ln(P_t / P_{t-1})
  - vol_10  : rolling 10-day std of ret (uses ret_{t-9..t})
  - vix_chg : VIX 5-day percent change = VIX_t / VIX_{t-5} - 1

StandardScaler is fit on in-sample only (2000-2017), then applied to OOS.
Saved columns: raw ret/vol_10/vix_chg plus scaled z_ret/z_vol_10/z_vix_chg.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "market_data.csv"
FEAT_CSV = ROOT / "data" / "features.csv"
SCALER_META = ROOT / "data" / "scaler_meta.txt"

IS_END = "2017-12-31"
OOS_START = "2018-01-01"
FEATURE_COLS = ["ret", "vol_10", "vix_chg"]


def load_prices() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, parse_dates=["Date"], index_col="Date")
    return df.sort_index()


def build_raw_features(prices: pd.DataFrame) -> pd.DataFrame:
    spy = prices["SPY"].astype(float)
    vix = prices["VIX"].astype(float)
    ret = np.log(spy / spy.shift(1))
    vol_10 = ret.rolling(window=10, min_periods=10).std()
    vix_chg = vix / vix.shift(5) - 1.0
    feat = pd.DataFrame(
        {
            "ret": ret,
            "vol_10": vol_10,
            "vix_chg": vix_chg,
            "SPY": spy,
            "VIX": vix,
            "XLV": prices["XLV"].astype(float),
            "SHY": prices["SHY"].astype(float),
        },
        index=prices.index,
    )
    return feat.dropna(how="any")


def split_and_scale(feat: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    is_mask = feat.index <= IS_END
    oos_mask = feat.index >= OOS_START
    X_is = feat.loc[is_mask, FEATURE_COLS]
    X_oos = feat.loc[oos_mask, FEATURE_COLS]

    scaler = StandardScaler()
    scaler.fit(X_is.values)

    Z = feat.copy()
    Z["z_ret"] = np.nan
    Z["z_vol_10"] = np.nan
    Z["z_vix_chg"] = np.nan
    Z.loc[is_mask, ["z_ret", "z_vol_10", "z_vix_chg"]] = scaler.transform(X_is.values)
    Z.loc[oos_mask, ["z_ret", "z_vol_10", "z_vix_chg"]] = scaler.transform(X_oos.values)

    meta = {
        "feature_cols": FEATURE_COLS,
        "scaled_cols": ["z_ret", "z_vol_10", "z_vix_chg"],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "is_start": str(X_is.index.min().date()),
        "is_end": str(X_is.index.max().date()),
        "is_n": int(len(X_is)),
        "oos_start": str(X_oos.index.min().date()) if len(X_oos) else "NA",
        "oos_end": str(X_oos.index.max().date()) if len(X_oos) else "NA",
        "oos_n": int(len(X_oos)),
        "vix_chg_def": "VIX_t / VIX_{t-5} - 1 (percent change over 5 trading days)",
        "vol_10_def": "ret.rolling(10).std() with min_periods=10",
        "ret_def": "ln(SPY_t / SPY_{t-1})",
    }
    return Z, meta


def main() -> None:
    prices = load_prices()
    feat = build_raw_features(prices)
    Z, meta = split_and_scale(feat)
    Z.to_csv(FEAT_CSV, index_label="Date")
    SCALER_META.write_text("\n".join(f"{k}={v}" for k, v in meta.items()) + "\n", encoding="utf-8")
    print("\n".join(f"{k}={v}" for k, v in meta.items()))
    print(f"Saved {FEAT_CSV}")


if __name__ == "__main__":
    main()
