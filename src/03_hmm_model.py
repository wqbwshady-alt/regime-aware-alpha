#!/usr/bin/env python3
"""
Stage 3: GaussianHMM training on in-sample only + causal forward filtering.

Critical design choices (documented for audit):
1. Model is fit ONLY on 2000-2017 standardized features.
2. State labels are remapped by ascending within-state SPY daily return std:
     0 = Bull / Low-Vol, 1 = Sideways / High-Vol, 2 = Crisis / Panic.
3. Inference NEVER uses model.predict() on the full OOS block (Viterbi would
   look ahead). We run a single-pass log-domain forward filter from the first
   in-sample day continuously through OOS, so the initial distribution is not
   reset at 2018. Model parameters remain IS-only.
4. For day t, the filtered posterior uses only observations up to t.
   We also spot-check that posteriors[-1] from score_samples on the prefix
   X[:t+1] matches our forward filter (end-of-sequence smooth == filter).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
FEAT_CSV = ROOT / "data" / "features.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

STATES_CSV = ROOT / "data" / "regime_states.csv"
ALIGN_TXT = ROOT / "data" / "hmm_alignment.txt"
CAUSAL_CHK = ROOT / "data" / "causal_check.txt"
REGIME_FIG = RESULTS / "oos_regime_spy.png"

IS_END = "2017-12-31"
OOS_START = "2018-01-01"
N_STATES = 3
RANDOM_STATE = 42
FEATURE_COLS = ["z_ret", "z_vol_10", "z_vix_chg"]

STATE_NAMES = {
    0: "Bull / Low-Vol",
    1: "Sideways / High-Vol",
    2: "Crisis / Panic",
}
STATE_COLORS = {
    0: "#c6efce",  # light green
    1: "#ffe699",  # light yellow
    2: "#f4cccc",  # light red
}


def log_forward_filter(
    X: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
) -> np.ndarray:
    """Causal filtered posteriors gamma_t(k) = P(s_t=k | x_1..x_t).

    Log-domain forward algorithm. Returns (T, K) probabilities.
    """
    from scipy.stats import multivariate_normal

    T, _ = X.shape
    K = len(startprob)
    log_start = np.log(np.clip(startprob, 1e-300, None))
    log_trans = np.log(np.clip(transmat, 1e-300, None))

    # Precompute emission log-likelihoods
    log_emiss = np.zeros((T, K))
    for k in range(K):
        rv = multivariate_normal(mean=means[k], cov=covars[k], allow_singular=True)
        log_emiss[:, k] = rv.logpdf(X)

    log_alpha = np.zeros((T, K))
    log_alpha[0] = log_start + log_emiss[0]
    for t in range(1, T):
        # log_alpha[t,j] = log_emiss[t,j] + logsumexp_i(log_alpha[t-1,i] + log_trans[i,j])
        for j in range(K):
            log_alpha[t, j] = log_emiss[t, j] + logsumexp(log_alpha[t - 1] + log_trans[:, j])

    # Normalize each row to get filtered posteriors
    post = np.zeros_like(log_alpha)
    for t in range(T):
        log_norm = logsumexp(log_alpha[t])
        post[t] = np.exp(log_alpha[t] - log_norm)
    return post


def align_states_by_vol(
    raw_states: np.ndarray, ret: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Map raw HMM component ids -> vol-ordered labels 0<1<2 by within-state ret std."""
    K = int(raw_states.max()) + 1
    vol = {}
    for k in range(K):
        mask = raw_states == k
        vol[k] = float(np.std(ret[mask], ddof=1)) if mask.sum() > 1 else np.inf
    order = sorted(vol.keys(), key=lambda k: vol[k])  # low vol -> high vol
    remap = {old: new for new, old in enumerate(order)}
    aligned = np.vectorize(remap.get)(raw_states)
    info = {
        "within_state_ret_std": {str(k): vol[k] for k in range(K)},
        "remap_raw_to_aligned": {str(k): remap[k] for k in range(K)},
        "aligned_meaning": {str(i): STATE_NAMES[i] for i in range(K)},
        "alignment_metric": "std of SPY daily log returns (ret) within each raw state on IS",
    }
    # Also return permutation for remapping model params: new_idx -> old_idx
    inv = np.array(order)  # inv[new] = old
    return aligned, inv, info


def remap_model_params(model: GaussianHMM, inv: np.ndarray) -> dict:
    """Reorder startprob/transmat/means/covars so index = aligned label."""
    # inv[new] = old
    start = model.startprob_[inv]
    trans = model.transmat_[inv][:, inv]
    means = model.means_[inv]
    covars = model.covars_[inv]
    return {"startprob": start, "transmat": trans, "means": means, "covars": covars}


def causal_check(
    X: np.ndarray, params: dict, our_post: np.ndarray, model: GaussianHMM, inv: np.ndarray, n_checks: int = 12
) -> list[str]:
    """Compare our forward filter vs prefix score_samples at random-ish indices."""
    lines = []
    T = len(X)
    # Remap hmmlearn raw posteriors via inv
    # score_samples uses the fitted model's original state order; remap columns
    idxs = np.linspace(50, T - 1, n_checks, dtype=int)
    max_abs = 0.0
    for t in idxs:
        # Prefix score_samples: end posterior is filtered (= smoothed at terminal)
        _, post_raw = model.score_samples(X[: t + 1])
        # post_raw columns are raw component order; remap to aligned
        term_raw = post_raw[-1]
        term_aligned = term_raw[inv]  # inv[new]=old => term_aligned[new] = term_raw[old]
        # Actually: term_raw[old]; we want term_aligned[new] = term_raw[inv[new]]
        term_aligned = np.array([term_raw[inv[new]] for new in range(len(inv))])
        diff = np.abs(term_aligned - our_post[t]).max()
        max_abs = max(max_abs, diff)
        lines.append(
            f"t={t} date_idx max|diff|={diff:.3e} our={our_post[t].round(4).tolist()} "
            f"prefix_ss={term_aligned.round(4).tolist()}"
        )
    lines.insert(0, f"max_abs_diff_across_checks={max_abs:.3e}")
    lines.insert(
        1,
        "method=prefix score_samples posteriors[-1] vs log-domain forward filter; "
        "at sequence end, smoothed posterior equals filtered posterior => causal",
    )
    lines.append("never_used=model.predict on full OOS (Viterbi look-ahead forbidden)")
    return lines


def plot_oos_regimes(df: pd.DataFrame, out_path: Path) -> dict:
    """Plot OOS SPY with regime background; return 2020-03 / 2022 diagnostics."""
    oos = df.loc[df.index >= OOS_START].copy()
    fig, ax = plt.subplots(figsize=(14, 5))
    # Background bands for contiguous regime runs
    states = oos["state"].values
    dates = oos.index
    i = 0
    while i < len(states):
        j = i
        while j + 1 < len(states) and states[j + 1] == states[i]:
            j += 1
        ax.axvspan(
            dates[i],
            dates[j],
            facecolor=STATE_COLORS[int(states[i])],
            alpha=0.85,
            lw=0,
        )
        i = j + 1

    # Normalize SPY to 1.0 at OOS start for readability
    spy_nav = oos["SPY"] / oos["SPY"].iloc[0]
    ax.plot(dates, spy_nav, color="#1f4e79", lw=1.2, label="SPY (normalized)")
    ax.set_title("Out-of-Sample Causal Regime Overlay on SPY (2018–2026)")
    ax.set_ylabel("SPY NAV (start=1)")
    ax.legend(loc="upper left")
    # Legend proxies for regimes
    from matplotlib.patches import Patch

    patches = [
        Patch(facecolor=STATE_COLORS[0], label="0 Bull / Low-Vol"),
        Patch(facecolor=STATE_COLORS[1], label="1 Sideways / High-Vol"),
        Patch(facecolor=STATE_COLORS[2], label="2 Crisis / Panic"),
    ]
    ax.legend(handles=patches + ax.get_legend_handles_labels()[0], loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    def period_stats(start: str, end: str) -> dict:
        sl = oos.loc[start:end]
        if sl.empty:
            return {"n": 0}
        vc = sl["state"].value_counts(normalize=True).to_dict()
        return {
            "n": int(len(sl)),
            "pct_0": float(vc.get(0, 0.0)),
            "pct_1": float(vc.get(1, 0.0)),
            "pct_2": float(vc.get(2, 0.0)),
            "mode_state": int(sl["state"].mode().iloc[0]),
            "first_crisis": str(sl.index[sl["state"] == 2][0].date())
            if (sl["state"] == 2).any()
            else None,
        }

    diag = {
        "2020-03": period_stats("2020-03-01", "2020-03-31"),
        "2020-02-15_to_2020-04-15": period_stats("2020-02-15", "2020-04-15"),
        "2022": period_stats("2022-01-01", "2022-12-31"),
        "2022-H1": period_stats("2022-01-01", "2022-06-30"),
        "oos_state_share": oos["state"].value_counts(normalize=True).to_dict(),
    }
    return diag


def main() -> None:
    feat = pd.read_csv(FEAT_CSV, parse_dates=["Date"], index_col="Date").sort_index()
    is_df = feat.loc[feat.index <= IS_END]
    X_is = is_df[FEATURE_COLS].values
    ret_is = is_df["ret"].values

    model = GaussianHMM(
        n_components=N_STATES,
        covariance_type="full",
        n_iter=200,
        random_state=RANDOM_STATE,
        tol=1e-3,
    )
    model.fit(X_is)

    # Temporary raw decode on IS for alignment only (not used for trading)
    raw_is = model.predict(X_is)
    aligned_is_viterbi, inv, align_info = align_states_by_vol(raw_is, ret_is)
    params = remap_model_params(model, inv)

    # Full-sample causal forward filter from first IS day (continuous through OOS)
    X_all = feat[FEATURE_COLS].values
    post = log_forward_filter(
        X_all,
        params["startprob"],
        params["transmat"],
        params["means"],
        params["covars"],
    )
    states = post.argmax(axis=1).astype(int)
    feat = feat.copy()
    feat["state"] = states
    feat["p0"] = post[:, 0]
    feat["p1"] = post[:, 1]
    feat["p2"] = post[:, 2]

    # Causal check on IS prefix (uses original model + remapping)
    chk_lines = causal_check(X_is, params, post[: len(X_is)], model, inv, n_checks=15)
    CAUSAL_CHK.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")
    print("Causal check:")
    print("\n".join(chk_lines[:5]))

    # Within-state vols after aligned filter on IS
    is_states = states[: len(X_is)]
    vol_aligned = {}
    for k in range(N_STATES):
        m = is_states == k
        vol_aligned[k] = float(np.std(ret_is[m], ddof=1)) if m.sum() > 1 else float("nan")
    align_info["filtered_IS_ret_std"] = {str(k): vol_aligned[k] for k in range(N_STATES)}
    # Feature means by aligned filtered state on IS
    feat_means_raw = {}
    feat_means_z = {}
    raw_cols = ["ret", "vol_10", "vix_chg"]
    for k in range(N_STATES):
        mask = is_states == k
        feat_means_raw[k] = {c: float(is_df[c].values[mask].mean()) for c in raw_cols}
        feat_means_z[k] = {c: float(is_df[c].values[mask].mean()) for c in FEATURE_COLS}
    align_info["filtered_IS_feature_means_raw"] = {str(k): feat_means_raw[k] for k in range(N_STATES)}
    align_info["filtered_IS_feature_means_scaled"] = {str(k): feat_means_z[k] for k in range(N_STATES)}
    align_info["n_iter_converged"] = bool(model.monitor_.converged)
    align_info["model_score_IS"] = float(model.score(X_is))

    import json

    ALIGN_TXT.write_text(json.dumps(align_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(align_info, indent=2))

    out_cols = ["ret", "vol_10", "vix_chg"] + FEATURE_COLS + ["SPY", "VIX", "XLV", "SHY", "state", "p0", "p1", "p2"]
    feat[out_cols].to_csv(STATES_CSV, index_label="Date")

    diag = plot_oos_regimes(feat, REGIME_FIG)
    (RESULTS / "oos_regime_diagnostics.json").write_text(
        json.dumps(diag, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print("OOS diagnostics:", json.dumps(diag, indent=2, default=str))
    print(f"Saved states -> {STATES_CSV}")
    print(f"Saved figure -> {REGIME_FIG}")


if __name__ == "__main__":
    main()
