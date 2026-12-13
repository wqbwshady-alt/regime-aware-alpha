#!/usr/bin/env python3
"""
Stage 4: Regime-mapped portfolio backtest with 1-day lag and turnover costs.

Allocation (applied AFTER shift(1) of the filtered state):
  state 0 (Bull)     -> 100% SPY
  state 1 (Sideways) -> 50% SPY + 50% XLV
  state 2 (Crisis)   -> 100% SHY

Execution / causality:
  Features and filtered state at close of day t are known after the close.
  Weights for day t's close-to-close return use state_{t-1} (shift 1).
  This avoids trading on the same close used to compute the signal.

Transaction cost (PRIMARY):
  cost_t = 0.001 * turnover_t
  turnover_t = 0.5 * sum_i |w_{i,t} - w_{i,t-1}|   (one-way turnover)
  i.e. 10 bps per unit of one-way turnover.

Also compute a secondary "fixed 10 bps per state-switch" series for comparison
in the report; primary metrics use turnover costs.

Benchmarks:
  - Buy & Hold SPY
  - 60/40 SPY/SHY, monthly rebalanced (bond leg = SHY; disclosed)
  - Optional: constant 50/50 SPY/XLV (minor comparator)

Risk-free for Sharpe: 0 (excess return = raw return). Disclosed in report.
Metrics reported for IS (2000-2017), OOS (2018-end), and Full sample.
Trading states are ALWAYS the causal filtered states (never Viterbi/smooth).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATES_CSV = ROOT / "data" / "regime_states.csv"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
RESULTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

IS_END = "2017-12-31"
OOS_START = "2018-01-01"
COST_BPS = 0.001  # 10 bps = 0.10%


def target_weights(state: int) -> np.ndarray:
    """Return weights [SPY, XLV, SHY]."""
    if state == 0:
        return np.array([1.0, 0.0, 0.0])
    if state == 1:
        return np.array([0.5, 0.5, 0.0])
    if state == 2:
        return np.array([0.0, 0.0, 1.0])
    return np.array([1.0, 0.0, 0.0])


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change()


def run_hmm_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """Build lagged weights, apply turnover costs, return daily net returns + nav."""
    # State known at close t -> weights for next day's return (index-aligned with r_t)
    lagged_state = df["state"].shift(1)
    # Simple returns of assets
    r = simple_returns(df[["SPY", "XLV", "SHY"]])
    r.columns = ["r_SPY", "r_XLV", "r_SHY"]

    out = df[["SPY", "XLV", "SHY", "state"]].copy()
    out = out.join(r)
    out["lag_state"] = lagged_state

    w_list = []
    for s in out["lag_state"]:
        if pd.isna(s):
            w_list.append(np.array([np.nan, np.nan, np.nan]))
        else:
            w_list.append(target_weights(int(s)))
    W = np.vstack(w_list)
    out["w_SPY"] = W[:, 0]
    out["w_XLV"] = W[:, 1]
    out["w_SHY"] = W[:, 2]

    # Gross portfolio return
    out["r_gross"] = (
        out["w_SPY"] * out["r_SPY"]
        + out["w_XLV"] * out["r_XLV"]
        + out["w_SHY"] * out["r_SHY"]
    )

    # Turnover vs previous day's weights (one-way)
    w_mat = out[["w_SPY", "w_XLV", "w_SHY"]].values
    turnover = np.full(len(out), np.nan)
    for t in range(1, len(out)):
        if np.any(np.isnan(w_mat[t])) or np.any(np.isnan(w_mat[t - 1])):
            continue
        turnover[t] = 0.5 * np.abs(w_mat[t] - w_mat[t - 1]).sum()
    # First valid weight day: treat as entering from cash (full deploy)
    first_valid = int(np.where(~np.isnan(w_mat[:, 0]))[0][0])
    turnover[first_valid] = 0.5 * np.abs(w_mat[first_valid] - np.array([0.0, 0.0, 0.0])).sum()
    out["turnover"] = turnover
    out["cost"] = COST_BPS * out["turnover"]
    out["r_net"] = out["r_gross"] - out["cost"].fillna(0.0)

    # Secondary: fixed 10 bps whenever lag_state changes
    switch = out["lag_state"].ne(out["lag_state"].shift(1)) & out["lag_state"].notna()
    # First day of lag_state also counts as a switch from nothing
    out["cost_fixed_switch"] = np.where(switch, COST_BPS, 0.0)
    out["r_net_fixed_switch"] = out["r_gross"] - out["cost_fixed_switch"]

    out = out.dropna(subset=["r_net", "lag_state"])
    out["nav"] = (1.0 + out["r_net"]).cumprod()
    out["nav_fixed_switch"] = (1.0 + out["r_net_fixed_switch"]).cumprod()
    return out


def buy_hold_spy(df: pd.DataFrame) -> pd.Series:
    r = df["SPY"].pct_change()
    return r


def sixty_forty_monthly(df: pd.DataFrame) -> pd.Series:
    """60% SPY / 40% SHY, rebalanced at month-end to target (next day holds target).

    Implementation: at each month start (or first day), set weights to 60/40;
    between rebalances, weights drift with returns. Cost 10 bps on one-way turnover
    at rebalance dates only (and initial entry).
    """
    px = df[["SPY", "SHY"]].copy()
    r = px.pct_change()
    months = px.index.to_period("M")
    rebalance = months != months.to_series().shift(1).to_numpy()

    w_spy = np.zeros(len(px))
    w_shy = np.zeros(len(px))
    rets = np.full(len(px), np.nan)
    # Initialize
    # Start after first return available
    start_i = 1
    w_s, w_b = 0.6, 0.4
    # entry cost
    entry_cost = COST_BPS * 0.5 * (abs(0.6 - 0) + abs(0.4 - 0))
    for i in range(start_i, len(px)):
        if rebalance[i] or i == start_i:
            # rebalance to target at today's open/close proxy: apply cost then earn today's return at target
            if i != start_i:
                # turnover from drifted weights
                turn = 0.5 * (abs(0.6 - w_s) + abs(0.4 - w_b))
                cost = COST_BPS * turn
            else:
                cost = entry_cost
            w_s, w_b = 0.6, 0.4
            rets[i] = w_s * r.iloc[i]["SPY"] + w_b * r.iloc[i]["SHY"] - cost
        else:
            rets[i] = w_s * r.iloc[i]["SPY"] + w_b * r.iloc[i]["SHY"]
            # drift
            w_s = w_s * (1 + r.iloc[i]["SPY"])
            w_b = w_b * (1 + r.iloc[i]["SHY"])
            tot = w_s + w_b
            w_s, w_b = w_s / tot, w_b / tot
        w_spy[i] = w_s
        w_shy[i] = w_b
    return pd.Series(rets, index=px.index, name="r_60_40")


def fifty_fifty_spy_xlv(df: pd.DataFrame) -> pd.Series:
    """Constant 50/50 SPY/XLV, monthly rebalance, same cost rule as 60/40."""
    px = df[["SPY", "XLV"]].copy()
    r = px.pct_change()
    months = px.index.to_period("M")
    rebalance = months != months.to_series().shift(1).to_numpy()
    rets = np.full(len(px), np.nan)
    start_i = 1
    w_a, w_b = 0.5, 0.5
    entry_cost = COST_BPS * 0.5 * (abs(0.5) + abs(0.5))
    for i in range(start_i, len(px)):
        if rebalance[i] or i == start_i:
            if i != start_i:
                turn = 0.5 * (abs(0.5 - w_a) + abs(0.5 - w_b))
                cost = COST_BPS * turn
            else:
                cost = entry_cost
            w_a, w_b = 0.5, 0.5
            rets[i] = w_a * r.iloc[i]["SPY"] + w_b * r.iloc[i]["XLV"] - cost
        else:
            rets[i] = w_a * r.iloc[i]["SPY"] + w_b * r.iloc[i]["XLV"]
            w_a = w_a * (1 + r.iloc[i]["SPY"])
            w_b = w_b * (1 + r.iloc[i]["XLV"])
            tot = w_a + w_b
            w_a, w_b = w_a / tot, w_b / tot
    return pd.Series(rets, index=px.index, name="r_50_50")


def metrics(r: pd.Series, rf: float = 0.0) -> dict:
    r = r.dropna()
    if len(r) < 5:
        return {"n": len(r)}
    ann = 252.0
    total_days = len(r)
    years = total_days / ann
    nav = (1.0 + r).cumprod()
    cagr = float(nav.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
    # Max drawdown
    peak = nav.cummax()
    dd = nav / peak - 1.0
    mdd = float(dd.min())
    # Sharpe with rf=0
    excess = r - rf / ann
    vol = float(excess.std(ddof=1) * np.sqrt(ann))
    mu = float(excess.mean() * ann)
    sharpe = mu / vol if vol > 1e-12 else float("nan")
    calmar = cagr / abs(mdd) if mdd < 0 else float("nan")
    return {
        "n_days": int(total_days),
        "years": round(years, 3),
        "CAGR": cagr,
        "MaxDD": mdd,
        "Sharpe": sharpe,
        "Calmar": calmar,
        "TotalReturn": float(nav.iloc[-1] - 1),
    }


def slice_period(r: pd.Series, start: str | None, end: str | None) -> pd.Series:
    s = r
    if start:
        s = s.loc[s.index >= start]
    if end:
        s = s.loc[s.index <= end]
    # Rebase not needed for metrics on returns
    return s


def main() -> None:
    df = pd.read_csv(STATES_CSV, parse_dates=["Date"], index_col="Date").sort_index()
    hmm = run_hmm_strategy(df)

    # Align all series on hmm index (has lag drop)
    idx = hmm.index
    r_spy = buy_hold_spy(df).reindex(idx)
    r_6040 = sixty_forty_monthly(df).reindex(idx)
    r_5050 = fifty_fifty_spy_xlv(df).reindex(idx)
    r_hmm = hmm["r_net"]
    r_hmm_fixed = hmm["r_net_fixed_switch"]

    strategies = {
        "BuyHold_SPY": r_spy,
        "60_40_SPY_SHY_monthly": r_6040,
        "HMM_regime_turnoverCost": r_hmm,
        "HMM_regime_fixedSwitchCost": r_hmm_fixed,
        "Const_50_50_SPY_XLV_monthly": r_5050,
    }

    periods = {
        "IS_2000_2017": (None, IS_END),
        "OOS_2018_end": (OOS_START, None),
        "Full": (None, None),
    }

    table = {}
    for pname, (ps, pe) in periods.items():
        table[pname] = {}
        for sname, series in strategies.items():
            table[pname][sname] = metrics(slice_period(series, ps, pe))

    (RESULTS / "performance_metrics.json").write_text(
        json.dumps(table, indent=2) + "\n", encoding="utf-8"
    )

    # Pretty CSV
    rows = []
    for pname, smap in table.items():
        for sname, m in smap.items():
            rows.append({"period": pname, "strategy": sname, **m})
    perf_df = pd.DataFrame(rows)
    perf_df.to_csv(RESULTS / "performance_metrics.csv", index=False)
    print(perf_df.to_string(index=False))

    # NAV chart (OOS + Full)
    def nav_from(r: pd.Series) -> pd.Series:
        r = r.dropna()
        return (1.0 + r).cumprod()

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=False)
    # Full sample
    ax = axes[0]
    for label, series, color, lw in [
        ("Buy & Hold SPY", r_spy, "#1f4e79", 1.5),
        ("60/40 SPY/SHY (monthly)", r_6040, "#7f7f7f", 1.2),
        ("HMM regime (turnover cost)", r_hmm, "#c00000", 1.5),
        ("50/50 SPY/XLV (monthly)", r_5050, "#70ad47", 1.0),
    ]:
        nav = nav_from(series)
        ax.plot(nav.index, nav.values, label=label, color=color, lw=lw)
    ax.set_yscale("log")
    ax.set_title("Full-sample NAV (log scale)")
    ax.legend(loc="upper left")
    ax.set_ylabel("NAV")

    # OOS
    ax = axes[1]
    for label, series, color, lw in [
        ("Buy & Hold SPY", r_spy.loc[OOS_START:], "#1f4e79", 1.5),
        ("60/40 SPY/SHY (monthly)", r_6040.loc[OOS_START:], "#7f7f7f", 1.2),
        ("HMM regime (turnover cost)", r_hmm.loc[OOS_START:], "#c00000", 1.5),
        ("50/50 SPY/XLV (monthly)", r_5050.loc[OOS_START:], "#70ad47", 1.0),
    ]:
        nav = nav_from(series)
        # rebase to 1 at OOS start
        nav = nav / nav.iloc[0]
        ax.plot(nav.index, nav.values, label=label, color=color, lw=lw)
    ax.set_title("Out-of-sample NAV (rebased to 1), 2018–end")
    ax.legend(loc="upper left")
    ax.set_ylabel("NAV")
    fig.tight_layout()
    nav_path = RESULTS / "nav_comparison.png"
    fig.savefig(nav_path, dpi=150)
    plt.close(fig)

    # Save daily strategy returns for audit
    daily = pd.DataFrame(
        {
            "r_spy": r_spy,
            "r_60_40": r_6040,
            "r_hmm": r_hmm,
            "r_hmm_fixed_switch": r_hmm_fixed,
            "r_50_50": r_5050,
            "lag_state": hmm["lag_state"],
            "turnover": hmm["turnover"],
        },
        index=idx,
    )
    daily.to_csv(RESULTS / "daily_strategy_returns.csv", index_label="Date")

    # Summary stats for report helpers
    summary = {
        "cost_model_primary": "0.10% * one-way turnover (0.5 * L1 weight change)",
        "cost_model_secondary": "0.10% flat whenever lag_state changes",
        "signal_lag": "state_t used for returns of day t+1 (shift 1)",
        "sharpe_rf": 0.0,
        "sixty_forty_bond": "SHY",
        "sixty_forty_rebalance": "monthly",
        "nav_figure": str(nav_path),
        "avg_daily_turnover_hmm": float(hmm["turnover"].mean()),
        "n_state_switches": int(hmm["lag_state"].ne(hmm["lag_state"].shift(1)).sum()),
    }
    (RESULTS / "backtest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved {nav_path}")


if __name__ == "__main__":
    main()
