#!/usr/bin/env python3
"""
Stage 5: Walk-forward (rolling) HMM retraining on SPY.

Does NOT overwrite static-model outputs from stages 3–4.

Rules (look-ahead safe):
  - train_window = 2520 trading days ending the day before each test block
  - step_size in {126, 252}; both are run
  - StandardScaler refit on the current train window only
  - Label alignment primary: ascending mean(vol_10) within each raw state on train
    (also record ascending std(ret) order; flag disagreements)
  - Causal log-domain forward filter from train start through the test block;
    never model.predict on the test block
  - Signal at close t executes on day t+1 (shift 1); cost = 0.001 * one-way turnover
  - Primary allocation (probability buffer, crisis threshold 0.65 fixed, not tuned):
        if p_crisis > 0.65: 100% SHY
        elif p_sideways > p_bull: 50% SPY + 50% XLV
        else: 100% SPY
  - Diagnostics: (a) hard argmax mapping; (b) buffer then always 100% SPY if not crisis
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEAT_CSV = ROOT / "data" / "features.csv"
DAILY_STATIC = ROOT / "results" / "daily_strategy_returns.csv"
PERF_STATIC = ROOT / "results" / "performance_metrics.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

OOS_START = "2018-01-01"
TRAIN_WINDOW = 2520
STEP_SIZES = (126, 252)
N_STATES = 3
RANDOM_STATE = 42
N_ITER = 200
TOL = 1e-3
COST_BPS = 0.001
CRISIS_THRESH = 0.65  # fixed; do not tune
RAW_FEATS = ["ret", "vol_10", "vix_chg"]

STATE_NAMES = {
    0: "Bull / Low-Vol",
    1: "Sideways / High-Vol",
    2: "Crisis / Panic",
}


def load_forward_filter():
    spec = importlib.util.spec_from_file_location(
        "hmm_model_static", ROOT / "src" / "03_hmm_model.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.log_forward_filter


log_forward_filter = load_forward_filter()


def target_weights_state(state: int) -> np.ndarray:
    if state == 0:
        return np.array([1.0, 0.0, 0.0])
    if state == 1:
        return np.array([0.5, 0.5, 0.0])
    if state == 2:
        return np.array([0.0, 0.0, 1.0])
    return np.array([1.0, 0.0, 0.0])


def weights_from_probs(p0: float, p1: float, p2: float, rule: str) -> np.ndarray:
    """Return [SPY, XLV, SHY] under the named rule."""
    if rule == "buffered":
        if p2 > CRISIS_THRESH:
            return np.array([0.0, 0.0, 1.0])
        if p1 > p0:
            return np.array([0.5, 0.5, 0.0])
        return np.array([1.0, 0.0, 0.0])
    if rule == "argmax":
        return target_weights_state(int(np.argmax([p0, p1, p2])))
    if rule == "buffer_spy_only":
        if p2 > CRISIS_THRESH:
            return np.array([0.0, 0.0, 1.0])
        return np.array([1.0, 0.0, 0.0])
    raise ValueError(rule)


def metrics(r: pd.Series, rf: float = 0.0) -> dict:
    r = r.dropna()
    if len(r) < 5:
        return {"n_days": len(r)}
    ann = 252.0
    years = len(r) / ann
    nav = (1.0 + r).cumprod()
    cagr = float(nav.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
    peak = nav.cummax()
    mdd = float((nav / peak - 1.0).min())
    excess = r - rf / ann
    vol = float(excess.std(ddof=1) * np.sqrt(ann))
    mu = float(excess.mean() * ann)
    sharpe = mu / vol if vol > 1e-12 else float("nan")
    calmar = cagr / abs(mdd) if mdd < 0 else float("nan")
    return {
        "n_days": int(len(r)),
        "years": float(years),
        "CAGR": cagr,
        "MaxDD": mdd,
        "Sharpe": sharpe,
        "Calmar": calmar,
        "TotalReturn": float(nav.iloc[-1] - 1.0),
    }


def verify_static_oos() -> None:
    """Stop if static OOS numbers no longer match the saved file / expected values."""
    daily = pd.read_csv(DAILY_STATIC, parse_dates=["Date"], index_col="Date").sort_index()
    oos = daily.loc[OOS_START:]
    spy_m = metrics(oos["r_spy"])
    hmm_m = metrics(oos["r_hmm"])
    expected = {
        "spy": {"CAGR": 0.138222, "MaxDD": -0.337173, "Sharpe": 0.774257, "Calmar": 0.409945},
        "hmm": {"CAGR": 0.074879, "MaxDD": -0.210234, "Sharpe": 0.634616, "Calmar": 0.356171},
    }
    for name, m, exp in [
        ("BuyHold_SPY", spy_m, expected["spy"]),
        ("HMM_static", hmm_m, expected["hmm"]),
    ]:
        for k, v in exp.items():
            if abs(m[k] - v) > 5e-4:
                raise RuntimeError(
                    f"Static OOS mismatch for {name}.{k}: got {m[k]}, expected ~{v}. STOP."
                )
    # Also cross-check CSV file headline rows
    perf = pd.read_csv(PERF_STATIC)
    row = perf[(perf["period"] == "OOS_2018_end") & (perf["strategy"] == "BuyHold_SPY")].iloc[0]
    if abs(float(row["CAGR"]) - 0.138222) > 5e-4:
        raise RuntimeError("performance_metrics.csv BuyHold_SPY OOS CAGR mismatch. STOP.")
    row = perf[
        (perf["period"] == "OOS_2018_end") & (perf["strategy"] == "HMM_regime_turnoverCost")
    ].iloc[0]
    if abs(float(row["CAGR"]) - 0.074879) > 5e-4:
        raise RuntimeError("performance_metrics.csv HMM OOS CAGR mismatch. STOP.")
    print("Static OOS verification OK.")
    print("  SPY:", {k: round(spy_m[k], 6) for k in ("CAGR", "MaxDD", "Sharpe", "Calmar")})
    print("  HMM:", {k: round(hmm_m[k], 6) for k in ("CAGR", "MaxDD", "Sharpe", "Calmar")})


def build_windows(idx: pd.DatetimeIndex, step: int) -> list[dict]:
    """Return list of {train_start, train_end, test_start, test_end} date positions."""
    oos_mask = idx >= OOS_START
    oos_positions = np.where(oos_mask)[0]
    windows = []
    for k, start_rel in enumerate(range(0, len(oos_positions), step)):
        test_start_pos = int(oos_positions[start_rel])
        end_rel = min(start_rel + step, len(oos_positions))
        test_end_pos = int(oos_positions[end_rel - 1])
        train_end_pos = test_start_pos - 1
        train_start_pos = train_end_pos - TRAIN_WINDOW + 1
        if train_start_pos < 0:
            raise RuntimeError(
                f"Not enough history for train window ending {idx[train_end_pos].date()}"
            )
        windows.append(
            {
                "step": step,
                "window_id": k,
                "train_start_pos": train_start_pos,
                "train_end_pos": train_end_pos,
                "test_start_pos": test_start_pos,
                "test_end_pos": test_end_pos,
                "train_start": str(idx[train_start_pos].date()),
                "train_end": str(idx[train_end_pos].date()),
                "test_start": str(idx[test_start_pos].date()),
                "test_end": str(idx[test_end_pos].date()),
                "train_n": TRAIN_WINDOW,
                "test_n": test_end_pos - test_start_pos + 1,
            }
        )
    return windows


def align_by_vol10_mean(
    raw_states: np.ndarray, vol_10: np.ndarray, ret: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Primary: sort raw components by mean(vol_10). Also record std(ret) order."""
    K = N_STATES
    vol_mean = {}
    ret_std = {}
    for k in range(K):
        mask = raw_states == k
        vol_mean[k] = float(vol_10[mask].mean()) if mask.sum() > 0 else float("inf")
        ret_std[k] = float(ret[mask].std(ddof=1)) if mask.sum() > 1 else float("inf")
    order_vol = sorted(vol_mean.keys(), key=lambda k: vol_mean[k])
    order_ret = sorted(ret_std.keys(), key=lambda k: ret_std[k])
    remap = {old: new for new, old in enumerate(order_vol)}
    inv = np.array(order_vol)  # inv[new] = old
    info = {
        "vol10_mean_by_raw": {str(k): vol_mean[k] for k in range(K)},
        "ret_std_by_raw": {str(k): ret_std[k] for k in range(K)},
        "order_by_vol10_mean": order_vol,
        "order_by_ret_std": order_ret,
        "alignment_disagree": order_vol != order_ret,
        "remap_raw_to_aligned": {str(k): remap[k] for k in range(K)},
        "inv_new_to_old": inv.tolist(),
        "primary_alignment": "mean(vol_10) ascending on train (Viterbi decode for labeling only)",
    }
    return inv, info


def remap_params(model: GaussianHMM, inv: np.ndarray) -> dict:
    return {
        "startprob": model.startprob_[inv].copy(),
        "transmat": model.transmat_[inv][:, inv].copy(),
        "means": model.means_[inv].copy(),
        "covars": model.covars_[inv].copy(),
    }


def run_walkforward(feat: pd.DataFrame, step: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit rolling models; return daily posteriors (incl. pre-OOS seed), window meta, audit."""
    idx = feat.index
    windows = build_windows(idx, step)
    raw = feat[RAW_FEATS].values
    vol_10 = feat["vol_10"].values
    ret = feat["ret"].values

    # Collect per-day posteriors for OOS (+ seed day before first OOS)
    records = []  # one row per calendar day we produce a signal for
    window_rows = []
    causal_diffs = []
    disagree_windows = []

    for w in windows:
        ts, te = w["train_start_pos"], w["train_end_pos"]
        xs, xe = w["test_start_pos"], w["test_end_pos"]

        X_train_raw = raw[ts : te + 1]
        scaler = StandardScaler()
        scaler.fit(X_train_raw)
        X_train = scaler.transform(X_train_raw)
        # Scale train+test contiguous block for filtering (same scaler)
        X_block_raw = raw[ts : xe + 1]
        X_block = scaler.transform(X_block_raw)

        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type="full",
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
            tol=TOL,
        )
        model.fit(X_train)
        converged = bool(model.monitor_.converged)
        n_iter_done = int(getattr(model.monitor_, "iter", N_ITER))

        # Alignment uses train Viterbi only (labeling), never for trading
        raw_train_states = model.predict(X_train)
        inv, align_info = align_by_vol10_mean(
            raw_train_states, vol_10[ts : te + 1], ret[ts : te + 1]
        )
        if align_info["alignment_disagree"]:
            disagree_windows.append(
                {
                    "step": step,
                    "window_id": w["window_id"],
                    "train_end": w["train_end"],
                    "order_vol10": align_info["order_by_vol10_mean"],
                    "order_ret_std": align_info["order_by_ret_std"],
                }
            )

        params = remap_params(model, inv)
        post = log_forward_filter(
            X_block,
            params["startprob"],
            params["transmat"],
            params["means"],
            params["covars"],
        )

        # Map block-local index -> absolute
        # Days to emit: for first window also emit train_end (seed); always emit test days
        emit_abs = list(range(xs, xe + 1))
        if w["window_id"] == 0:
            emit_abs = [te] + emit_abs

        for abs_i in emit_abs:
            local = abs_i - ts
            p = post[local]
            records.append(
                {
                    "Date": idx[abs_i],
                    "step": step,
                    "window_id": w["window_id"],
                    "p0": float(p[0]),
                    "p1": float(p[1]),
                    "p2": float(p[2]),
                    "state_argmax": int(p.argmax()),
                }
            )

        # Causal spot-check: a few dates in this test block (and one in train)
        check_locals = []
        train_len = te - ts + 1
        check_locals.append(min(200, train_len - 1))
        test_len = xe - xs + 1
        for frac in (0.25, 0.75):
            check_locals.append(train_len + int(frac * (test_len - 1)))
        check_locals.append(train_len + test_len - 1)  # last test day
        for local_t in sorted(set(check_locals)):
            if local_t < 1 or local_t >= len(X_block):
                continue
            # Prefix score_samples on scaled block prefix; remap columns
            _, post_raw = model.score_samples(X_block[: local_t + 1])
            term_raw = post_raw[-1]
            term_aligned = np.array([term_raw[inv[new]] for new in range(N_STATES)])
            diff = float(np.abs(term_aligned - post[local_t]).max())
            causal_diffs.append(
                {
                    "step": step,
                    "window_id": w["window_id"],
                    "date": str(idx[ts + local_t].date()),
                    "max_abs_diff": diff,
                }
            )

        window_rows.append(
            {
                **{k: w[k] for k in (
                    "step", "window_id", "train_start", "train_end",
                    "test_start", "test_end", "train_n", "test_n",
                )},
                "scaler_mean": json.dumps(scaler.mean_.tolist()),
                "scaler_scale": json.dumps(scaler.scale_.tolist()),
                "remap_raw_to_aligned": json.dumps(align_info["remap_raw_to_aligned"]),
                "order_by_vol10_mean": json.dumps(align_info["order_by_vol10_mean"]),
                "order_by_ret_std": json.dumps(align_info["order_by_ret_std"]),
                "alignment_disagree": align_info["alignment_disagree"],
                "vol10_mean_by_raw": json.dumps(align_info["vol10_mean_by_raw"]),
                "ret_std_by_raw": json.dumps(align_info["ret_std_by_raw"]),
                "converged": converged,
                "n_iter": n_iter_done,
                "model_score_train": float(model.score(X_train)),
            }
        )
        print(
            f"  step={step} win={w['window_id']:02d} "
            f"train {w['train_start']}→{w['train_end']} "
            f"test {w['test_start']}→{w['test_end']} "
            f"conv={converged} disagree={align_info['alignment_disagree']}"
        )

    post_df = pd.DataFrame(records).drop_duplicates(subset=["Date"], keep="last")
    post_df = post_df.set_index("Date").sort_index()
    win_df = pd.DataFrame(window_rows)
    audit = {
        "step": step,
        "n_windows": len(windows),
        "first_train": windows[0]["train_start"] + " → " + windows[0]["train_end"],
        "last_train": windows[-1]["train_start"] + " → " + windows[-1]["train_end"],
        "first_test": windows[0]["test_start"] + " → " + windows[0]["test_end"],
        "last_test": windows[-1]["test_start"] + " → " + windows[-1]["test_end"],
        "causal_max_abs_diff": float(max(d["max_abs_diff"] for d in causal_diffs))
        if causal_diffs
        else float("nan"),
        "causal_checks": causal_diffs,
        "alignment_disagreements": disagree_windows,
        "n_alignment_disagreements": len(disagree_windows),
    }
    return post_df, win_df, audit


def apply_strategy(
    feat: pd.DataFrame, post_df: pd.DataFrame, rule: str
) -> pd.DataFrame:
    """Build lagged weights and net returns for OOS using the given mapping rule."""
    # Signal series includes seed day 2017-12-29
    sig = post_df[["p0", "p1", "p2", "state_argmax", "window_id"]].copy()
    # Lagged signal for returns on day t
    lag = sig.shift(1)

    oos = feat.loc[feat.index >= OOS_START, ["SPY", "XLV", "SHY"]].copy()
    r = oos.pct_change()
    # First OOS day still needs a return; pct_change vs prior close (2017-12-29) is fine
    # Recompute first row using prior close from feat
    prior = feat.loc[feat.index < OOS_START, ["SPY", "XLV", "SHY"]].iloc[-1]
    first_idx = oos.index[0]
    r.loc[first_idx, "SPY"] = oos.loc[first_idx, "SPY"] / prior["SPY"] - 1.0
    r.loc[first_idx, "XLV"] = oos.loc[first_idx, "XLV"] / prior["XLV"] - 1.0
    r.loc[first_idx, "SHY"] = oos.loc[first_idx, "SHY"] / prior["SHY"] - 1.0

    out = oos.copy()
    out["r_SPY"] = r["SPY"]
    out["r_XLV"] = r["XLV"]
    out["r_SHY"] = r["SHY"]

    # Align lag probs to OOS index
    lag_oos = lag.reindex(out.index)
    # Same-day (unlagged) for diagnostics
    sig_oos = sig.reindex(out.index)

    w_list = []
    for i, dt in enumerate(out.index):
        row = lag_oos.loc[dt]
        if pd.isna(row["p0"]):
            w_list.append(np.array([np.nan, np.nan, np.nan]))
        else:
            w_list.append(
                weights_from_probs(float(row["p0"]), float(row["p1"]), float(row["p2"]), rule)
            )
    W = np.vstack(w_list)
    out["w_SPY"] = W[:, 0]
    out["w_XLV"] = W[:, 1]
    out["w_SHY"] = W[:, 2]
    out["lag_p0"] = lag_oos["p0"].values
    out["lag_p1"] = lag_oos["p1"].values
    out["lag_p2"] = lag_oos["p2"].values
    out["lag_state_argmax"] = lag_oos["state_argmax"].values
    out["p0"] = sig_oos["p0"].values
    out["p1"] = sig_oos["p1"].values
    out["p2"] = sig_oos["p2"].values
    out["state_argmax"] = sig_oos["state_argmax"].values
    out["window_id"] = sig_oos["window_id"].values

    out["r_gross"] = (
        out["w_SPY"] * out["r_SPY"]
        + out["w_XLV"] * out["r_XLV"]
        + out["w_SHY"] * out["r_SHY"]
    )

    w_mat = out[["w_SPY", "w_XLV", "w_SHY"]].values
    turnover = np.full(len(out), np.nan)
    for t in range(1, len(out)):
        if np.any(np.isnan(w_mat[t])) or np.any(np.isnan(w_mat[t - 1])):
            continue
        turnover[t] = 0.5 * np.abs(w_mat[t] - w_mat[t - 1]).sum()
    first_valid = int(np.where(~np.isnan(w_mat[:, 0]))[0][0])
    turnover[first_valid] = 0.5 * np.abs(w_mat[first_valid] - np.zeros(3)).sum()
    out["turnover"] = turnover
    out["cost"] = COST_BPS * out["turnover"]
    out["r_net"] = out["r_gross"] - out["cost"].fillna(0.0)
    out = out.dropna(subset=["r_net", "w_SPY"])
    out["nav"] = (1.0 + out["r_net"]).cumprod()

    # Allocation label for change counting
    def alloc_label(row):
        if row["w_SHY"] >= 0.99:
            return "crisis_shy"
        if row["w_XLV"] >= 0.49:
            return "sideways_mix"
        return "bull_spy"

    out["alloc"] = out.apply(alloc_label, axis=1)
    return out


def plot_nav(
    series_map: dict[str, pd.Series],
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = {
        "Buy & Hold SPY": "#1f4e79",
        "Static HMM (turnover cost)": "#c00000",
        "WF HMM step=252 buffered": "#ed7d31",
        "WF HMM step=126 buffered": "#70ad47",
        "WF HMM step=252 argmax": "#7030a0",
        "WF HMM step=126 argmax": "#00b0f0",
    }
    for label, r in series_map.items():
        r = r.dropna()
        nav = (1.0 + r).cumprod()
        nav = nav / nav.iloc[0]
        ax.plot(
            nav.index,
            nav.values,
            label=label,
            color=colors.get(label, None),
            lw=1.4,
        )
    ax.set_title(title)
    ax.set_ylabel("NAV (rebased to 1)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    verify_static_oos()

    feat = pd.read_csv(FEAT_CSV, parse_dates=["Date"], index_col="Date").sort_index()
    # Use raw feature columns only for walk-forward scaling
    assert all(c in feat.columns for c in RAW_FEATS)

    daily_static = pd.read_csv(
        DAILY_STATIC, parse_dates=["Date"], index_col="Date"
    ).sort_index()
    r_spy_oos = daily_static.loc[OOS_START:, "r_spy"]
    r_hmm_static_oos = daily_static.loc[OOS_START:, "r_hmm"]

    all_win = []
    all_audits = {}
    strategy_returns = {}  # key -> Series
    strategy_meta = {}

    for step in STEP_SIZES:
        print(f"\n=== Walk-forward step={step} ===")
        post_df, win_df, audit = run_walkforward(feat, step)
        all_win.append(win_df)
        all_audits[step] = audit
        print(
            f"  windows={audit['n_windows']} "
            f"first_train={audit['first_train']} last_train={audit['last_train']}"
        )
        print(f"  causal_max_abs_diff={audit['causal_max_abs_diff']:.3e}")
        print(f"  alignment_disagreements={audit['n_alignment_disagreements']}")

        for rule, tag in [
            ("buffered", "buffered"),
            ("argmax", "argmax"),
            ("buffer_spy_only", "buffer_spy_only"),
        ]:
            out = apply_strategy(feat, post_df, rule)
            key = f"wf_step{step}_{tag}"
            strategy_returns[key] = out["r_net"]
            n_alloc_changes = int(out["alloc"].ne(out["alloc"].shift(1)).sum())
            strategy_meta[key] = {
                "avg_daily_turnover": float(out["turnover"].mean()),
                "sum_turnover": float(out["turnover"].sum()),
                "n_alloc_changes": n_alloc_changes,
                "rule": rule,
                "step": step,
                "crisis_thresh": CRISIS_THRESH if rule != "argmax" else None,
            }
            # Keep detailed daily for primary buffered rules
            if rule == "buffered":
                out_save = out.copy()
                out_save["r_net_argmax"] = apply_strategy(feat, post_df, "argmax")["r_net"]
                out_save["r_net_buffer_spy_only"] = apply_strategy(
                    feat, post_df, "buffer_spy_only"
                )["r_net"]
                # stash under step-specific name later

        # Save per-step daily for buffered (primary) with probs
        out_buf = apply_strategy(feat, post_df, "buffered")
        out_arg = apply_strategy(feat, post_df, "argmax")
        out_spy = apply_strategy(feat, post_df, "buffer_spy_only")
        daily_step = pd.DataFrame(
            {
                f"r_wf{step}_buffered": out_buf["r_net"],
                f"r_wf{step}_argmax": out_arg["r_net"],
                f"r_wf{step}_buffer_spy_only": out_spy["r_net"],
                f"turnover_wf{step}_buffered": out_buf["turnover"],
                f"turnover_wf{step}_argmax": out_arg["turnover"],
                f"p0_wf{step}": out_buf["p0"],
                f"p1_wf{step}": out_buf["p1"],
                f"p2_wf{step}": out_buf["p2"],
                f"state_argmax_wf{step}": out_buf["state_argmax"],
                f"alloc_wf{step}_buffered": out_buf["alloc"],
                f"window_id_wf{step}": out_buf["window_id"],
            },
            index=out_buf.index,
        )
        if step == STEP_SIZES[0]:
            daily_all = daily_step
        else:
            daily_all = daily_all.join(daily_step, how="outer")

    # Attach benchmarks
    daily_all = daily_all.join(
        pd.DataFrame(
            {"r_spy": r_spy_oos, "r_hmm_static": r_hmm_static_oos},
        ),
        how="left",
    )
    daily_all.to_csv(RESULTS / "walkforward_daily.csv", index_label="Date")

    win_all = pd.concat(all_win, ignore_index=True)
    win_all.to_csv(RESULTS / "walkforward_windows.csv", index=False)

    # Metrics table
    rows = []
    # Benchmarks
    for name, series in [
        ("BuyHold_SPY", r_spy_oos),
        ("Static_HMM_turnoverCost", r_hmm_static_oos),
    ]:
        m = metrics(series)
        # turnover for static
        if name.startswith("Static"):
            turn = float(daily_static.loc[OOS_START:, "turnover"].mean())
            n_sw = int(
                daily_static.loc[OOS_START:, "lag_state"]
                .ne(daily_static.loc[OOS_START:, "lag_state"].shift(1))
                .sum()
            )
        else:
            turn, n_sw = 0.0, 0
        rows.append(
            {
                "strategy": name,
                "family": "benchmark",
                "step": None,
                "rule": None,
                "is_headline": name in ("BuyHold_SPY", "Static_HMM_turnoverCost"),
                **m,
                "avg_daily_turnover": turn,
                "n_alloc_or_state_changes": n_sw,
            }
        )

    for key, series in strategy_returns.items():
        meta = strategy_meta[key]
        m = metrics(series)
        # Headline: step 252 buffered is primary walk-forward
        is_headline = meta["step"] == 252 and meta["rule"] == "buffered"
        rows.append(
            {
                "strategy": key,
                "family": "walkforward",
                "step": meta["step"],
                "rule": meta["rule"],
                "is_headline": is_headline,
                **m,
                "avg_daily_turnover": meta["avg_daily_turnover"],
                "n_alloc_or_state_changes": meta["n_alloc_changes"],
                "sum_turnover": meta["sum_turnover"],
            }
        )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULTS / "walkforward_metrics.csv", index=False)
    print("\n=== OOS Metrics ===")
    show_cols = [
        "strategy", "step", "rule", "CAGR", "MaxDD", "Sharpe", "Calmar",
        "avg_daily_turnover", "n_alloc_or_state_changes",
    ]
    print(metrics_df[show_cols].to_string(index=False))

    # Charts
    # Headline: three lines with step=252 buffered
    plot_nav(
        {
            "Buy & Hold SPY": r_spy_oos,
            "Static HMM (turnover cost)": r_hmm_static_oos,
            "WF HMM step=252 buffered": strategy_returns["wf_step252_buffered"],
        },
        RESULTS / "walkforward_nav_comparison.png",
        "OOS NAV: Buy&Hold SPY vs Static HMM vs Walk-Forward HMM (step=252, buffered)",
    )
    # Second chart: step=126 buffered vs same benchmarks
    plot_nav(
        {
            "Buy & Hold SPY": r_spy_oos,
            "Static HMM (turnover cost)": r_hmm_static_oos,
            "WF HMM step=126 buffered": strategy_returns["wf_step126_buffered"],
        },
        RESULTS / "walkforward_nav_comparison_step126.png",
        "OOS NAV: Buy&Hold SPY vs Static HMM vs Walk-Forward HMM (step=126, buffered)",
    )
    # Optional combined WF comparison
    plot_nav(
        {
            "Buy & Hold SPY": r_spy_oos,
            "Static HMM (turnover cost)": r_hmm_static_oos,
            "WF HMM step=252 buffered": strategy_returns["wf_step252_buffered"],
            "WF HMM step=126 buffered": strategy_returns["wf_step126_buffered"],
            "WF HMM step=252 argmax": strategy_returns["wf_step252_argmax"],
        },
        RESULTS / "walkforward_nav_variants.png",
        "OOS NAV variants: walk-forward step/rule comparison",
    )

    # Regime behavior notes for 2020-03 and 2022
    regime_notes = {}
    for step in STEP_SIZES:
        d = daily_all
        p2 = d[f"p2_wf{step}"]
        st = d[f"state_argmax_wf{step}"]
        alloc = d[f"alloc_wf{step}_buffered"]

        def period(start, end):
            sl_st = st.loc[start:end]
            sl_p2 = p2.loc[start:end]
            sl_al = alloc.loc[start:end]
            return {
                "n": int(sl_st.dropna().shape[0]),
                "pct_argmax_crisis": float((sl_st == 2).mean()) if len(sl_st) else None,
                "pct_argmax_sideways": float((sl_st == 1).mean()) if len(sl_st) else None,
                "pct_argmax_bull": float((sl_st == 0).mean()) if len(sl_st) else None,
                "pct_days_p2_gt_0.65": float((sl_p2 > CRISIS_THRESH).mean()) if len(sl_p2) else None,
                "pct_alloc_shy": float((sl_al == "crisis_shy").mean()) if len(sl_al) else None,
                "mean_p2": float(sl_p2.mean()) if len(sl_p2) else None,
                "first_day_p2_gt_0.65": str(sl_p2.index[sl_p2 > CRISIS_THRESH][0].date())
                if (sl_p2 > CRISIS_THRESH).any()
                else None,
                "first_argmax_crisis": str(sl_st.index[sl_st == 2][0].date())
                if (sl_st == 2).any()
                else None,
            }

        regime_notes[str(step)] = {
            "2020-03": period("2020-03-01", "2020-03-31"),
            "2020-02-15_to_2020-04-15": period("2020-02-15", "2020-04-15"),
            "2022": period("2022-01-01", "2022-12-31"),
            "2022-H1": period("2022-01-01", "2022-06-30"),
        }

    audit_path = RESULTS / "walkforward_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "crisis_threshold": CRISIS_THRESH,
                "train_window": TRAIN_WINDOW,
                "primary_headline_step": 252,
                "primary_rule": (
                    "if p_crisis > 0.65: 100% SHY; "
                    "elif p_sideways > p_bull: 50/50 SPY/XLV; else 100% SPY"
                ),
                "audits_by_step": {
                    str(k): {
                        **{kk: vv for kk, vv in v.items() if kk != "causal_checks"},
                        "causal_n_checks": len(v["causal_checks"]),
                        "causal_max_abs_diff": v["causal_max_abs_diff"],
                    }
                    for k, v in all_audits.items()
                },
                "regime_notes": regime_notes,
                "strategy_meta": strategy_meta,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    # Chinese notes
    m252 = metrics_df[metrics_df["strategy"] == "wf_step252_buffered"].iloc[0]
    m126 = metrics_df[metrics_df["strategy"] == "wf_step126_buffered"].iloc[0]
    mstat = metrics_df[metrics_df["strategy"] == "Static_HMM_turnoverCost"].iloc[0]
    mspy = metrics_df[metrics_df["strategy"] == "BuyHold_SPY"].iloc[0]
    m252a = metrics_df[metrics_df["strategy"] == "wf_step252_argmax"].iloc[0]
    m252s = metrics_df[metrics_df["strategy"] == "wf_step252_buffer_spy_only"].iloc[0]

    def pct(x):
        return f"{100 * float(x):.2f}%"

    def num(x):
        return f"{float(x):.4f}"

    disagree_txt = []
    for step, audit in all_audits.items():
        if audit["n_alignment_disagreements"]:
            disagree_txt.append(
                f"- step={step}: {audit['n_alignment_disagreements']} 个窗口 "
                f"vol_10 均值排序与收益标准差排序不一致：{audit['alignment_disagreements']}"
            )
        else:
            disagree_txt.append(f"- step={step}: 全部窗口两种对齐方式一致。")

    notes = f"""# 滚动重训练（Walk-Forward）实验说明

生成时间：本地运行 `src/05_walkforward.py`。**未调参**；危机概率阈值固定为 **0.65**。

## 规则摘要

1. **训练窗**：每个测试块开始前最近 **2520** 个交易日；样本外测试从 **2018-01-02** 起，至 **2026-12-01**。
2. **步长**：半年（126）与一年（252）均已计算。主展示步长取 **252**（降低重训频率、控制换手）。
3. **标准化**：每个窗口仅在训练窗内 `fit` StandardScaler，再用同一参数变换该窗过滤用到的训练+测试观测。**未使用**静态 `z_*` 列。
4. **状态对齐（主）**：按训练窗内各隐状态的 **vol_10 均值** 升序重标为 0/1/2。同时记录按 **ret 标准差** 的排序；若不一致会在窗口表与下文标明。
5. **推理**：从该窗训练起点起做对数域前向过滤，贯穿测试块；**禁止**对测试块调用 `model.predict`（维特比）。首日 2018-01-02 的滞后信号来自第一窗模型在 **2017-12-29** 的过滤后验，不借用静态模型状态。
6. **主仓位映射（缓冲）**：
   - `p_crisis > 0.65` → 100% SHY
   - 否则若 `p_sideways > p_bull` → 50% SPY + 50% XLV
   - 否则 → 100% SPY  
   含义：即便 argmax 是危机，只要危机概率 ≤ 0.65，也不切短债，而回落到牛/震中概率更高的一侧。
7. **成本**：与静态回测相同，`cost = 0.001 × 单边换手`，`turnover = 0.5 × Σ|Δw|`；信号 `shift(1)`。

## 诊断变体（非主结论）

- **argmax**：滚动重训 + 原硬切状态映射（无 0.65 缓冲）。
- **buffer_spy_only**：有 0.65 缓冲，但未过线时一律 100% SPY（去掉 XLV 袖套）。

## 窗口与因果检查

| 步长 | 重训次数 | 首窗训练 | 末窗训练 | 因果检查 max|Δ| |
|-----:|--------:|----------|----------|----------------:|
| 126 | {all_audits[126]["n_windows"]} | {all_audits[126]["first_train"]} | {all_audits[126]["last_train"]} | {all_audits[126]["causal_max_abs_diff"]:.3e} |
| 252 | {all_audits[252]["n_windows"]} | {all_audits[252]["first_train"]} | {all_audits[252]["last_train"]} | {all_audits[252]["causal_max_abs_diff"]:.3e} |

对齐分歧：
{chr(10).join(disagree_txt)}

## 样本外指标（2018-01-02 → 2026-12-01）

| 策略 | 年化收益 | 最大回撤 | 夏普 | 卡玛 | 日均换手 | 调仓/状态切换次数 |
|------|--------:|--------:|-----:|-----:|--------:|------------------:|
| 死拿 SPY | {pct(mspy["CAGR"])} | {pct(mspy["MaxDD"])} | {num(mspy["Sharpe"])} | {num(mspy["Calmar"])} | {num(mspy["avg_daily_turnover"])} | {int(mspy["n_alloc_or_state_changes"])} |
| 静态 HMM | {pct(mstat["CAGR"])} | {pct(mstat["MaxDD"])} | {num(mstat["Sharpe"])} | {num(mstat["Calmar"])} | {num(mstat["avg_daily_turnover"])} | {int(mstat["n_alloc_or_state_changes"])} |
| WF step=252 缓冲（主） | {pct(m252["CAGR"])} | {pct(m252["MaxDD"])} | {num(m252["Sharpe"])} | {num(m252["Calmar"])} | {num(m252["avg_daily_turnover"])} | {int(m252["n_alloc_or_state_changes"])} |
| WF step=126 缓冲 | {pct(m126["CAGR"])} | {pct(m126["MaxDD"])} | {num(m126["Sharpe"])} | {num(m126["Calmar"])} | {num(m126["avg_daily_turnover"])} | {int(m126["n_alloc_or_state_changes"])} |
| WF step=252 argmax | {pct(m252a["CAGR"])} | {pct(m252a["MaxDD"])} | {num(m252a["Sharpe"])} | {num(m252a["Calmar"])} | {num(m252a["avg_daily_turnover"])} | {int(m252a["n_alloc_or_state_changes"])} |
| WF step=252 buffer→SPY | {pct(m252s["CAGR"])} | {pct(m252s["MaxDD"])} | {num(m252s["Sharpe"])} | {num(m252s["Calmar"])} | {num(m252s["avg_daily_turnover"])} | {int(m252s["n_alloc_or_state_changes"])} |

完整表见 `results/walkforward_metrics.csv`。

## 2020-03 / 2022 体制行为（简）

详见 `results/walkforward_audit.json` → `regime_notes`。缓冲规则下，真正切到 SHY 的日子是 `p2 > 0.65` 的子集，通常少于 argmax=危机的天数。

## 结论态度

本实验**不**为了刷指标去调 0.65。若滚动重训或缓冲未能同时抬升收益并压过死拿/静态 HMM，报告中如实写出：保护尾部与牺牲中枢收益之间的权衡仍然存在；滚动更新不保证样本外战胜静态参数。

## 产出文件

- `src/05_walkforward.py`
- `results/walkforward_nav_comparison.png`（主图：SPY / 静态 HMM / WF-252 缓冲）
- `results/walkforward_nav_comparison_step126.png`
- `results/walkforward_nav_variants.png`
- `results/walkforward_metrics.csv`
- `results/walkforward_daily.csv`
- `results/walkforward_windows.csv`
- `results/walkforward_audit.json`
- `results/walkforward_notes.md`
"""
    (RESULTS / "walkforward_notes.md").write_text(notes, encoding="utf-8")
    print(f"\nSaved notes -> {RESULTS / 'walkforward_notes.md'}")
    print(f"Saved metrics -> {RESULTS / 'walkforward_metrics.csv'}")
    print(f"Saved daily -> {RESULTS / 'walkforward_daily.csv'}")
    print(f"Saved windows -> {RESULTS / 'walkforward_windows.csv'}")
    print(f"Saved charts under {RESULTS}")


if __name__ == "__main__":
    main()
