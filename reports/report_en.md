# HMM Regime Detection & Dynamic Risk Overlay — English Summary

This is the English companion to `reports/report_zh.md`. All numbers are from the local run in `/workspace/regime-aware-alpha` on 2026-12-13 (Asia/Shanghai). Repository: https://github.com/wqbwshady-alt/regime-aware-alpha

## Setup in one paragraph

We fit a 3-state Gaussian HMM on standardized features `ret`, `vol_10`, `vix_chg` using **2002–2017 only**, align states by ascending within-state SPY return volatility, then decode **2018–2026-12-01** with a **causal forward filter** (continuous from the first in-sample day; parameters frozen). Allocation after a **1-day lag**: Bull→100% SPY, Sideways→50/50 SPY/XLV, Crisis→100% SHY, costing **10 bps × one-way turnover**.

## Data caveat

Intersection of SPY/VIX/XLV/SHY: **2002-07-30 → 2026-12-01** (6125 rows). Start is limited by SHY's 2002 listing. Through 2026-07-17 the source is a yfinance adjusted-price mirror; 2026-07-20 → 2026-12-01 is spliced from Nasdaq closes with cash dividends added back, plus CBOE VIX.

## Results (primary cost model)

| Period | Strategy | CAGR | MaxDD | Sharpe | Calmar |
|--------|----------|------|-------|--------|--------|
| IS | SPY | 9.58% | −55.2% | 0.59 | 0.17 |
| IS | 60/40 | 6.75% | −35.2% | 0.66 | 0.19 |
| IS | HMM | 9.34% | −23.7% | 0.80 | 0.39 |
| OOS | SPY | 13.82% | −33.7% | 0.77 | 0.41 |
| OOS | 60/40 | 9.30% | −20.1% | 0.85 | 0.46 |
| OOS | HMM | 7.49% | −21.0% | 0.63 | 0.36 |

## Regime checks

- Mar 2020: **100% crisis**; first crisis flag **2020-02-24** (~3 sessions after the Feb-19 peak).
- 2022: ~62% sideways / ~38% crisis — intermittent stress, not a continuous panic label.

## Takeaway

HMM **did** compress left-tail risk in-sample and during the 2020 air-pocket, with a visible **1–3 day recognition/execution lag**. Out of sample it **did not** beat 60/40 on return or Sharpe; defensive sleeves bought crash protection and sold some of the AI bull. That restrained claim is the intended academic tone.

Figures: `results/oos_regime_spy.png`, `results/nav_comparison.png`.
