# Regime-Aware Alpha: HMM Market-Regime Detection and Dynamic Risk Control

Research title (ZH): **基于隐马尔可夫模型（HMM）与波动率特征的跨市场体制识别与动态风控研究**

A reproducible, look-ahead-safe study of a three-state Gaussian HMM for equity-market regimes, with a lagged allocation overlay across SPY, XLV, and SHY, plus a walk-forward retraining extension.

Repository: https://github.com/wqbwshady-alt/regime-aware-alpha

## Headline result

On the out-of-sample window **2018-01-02 to 2026-12-01**, the static HMM reduced maximum drawdown versus buy-and-hold SPY, but it did **not** beat SPY on CAGR, Sharpe, or Calmar. A monthly 60/40 SPY/SHY portfolio had a slightly smaller drawdown and a higher Sharpe than the static HMM.

The walk-forward model, retrained on a rolling 10-year window, kept crash protection in February–March 2020, but lagged both buy-and-hold SPY and the static HMM on CAGR, Sharpe, and Calmar. Its maximum drawdown was also worse than the static HMM.

![Full-sample and out-of-sample NAV of the static HMM](results/full_vs_oos_nav.png)

![Out-of-sample NAV: buy-and-hold SPY, static HMM, walk-forward HMM](results/wf_comparison_nav.png)

### Out-of-sample metrics, 2018-01-02 to 2026-12-01

Volatility is the annualized standard deviation of daily returns, `std × sqrt(252)`. Sharpe uses a risk-free rate of 0. Costs for the HMM strategies are 0.10% times one-way turnover.

| Strategy | CAGR | Ann. volatility | Max drawdown | Sharpe | Calmar |
|---|---:|---:|---:|---:|---:|
| Buy & Hold SPY | 13.82% | 19.08% | −33.72% | 0.774 | 0.410 |
| Static HMM | 7.49% | 12.64% | −21.02% | 0.635 | 0.356 |
| Walk-forward HMM, step 252, buffered | 2.56% | 12.03% | −24.53% | 0.271 | 0.105 |
| Walk-forward HMM, step 126, buffered | 3.43% | 11.93% | −24.92% | 0.342 | 0.138 |
| 60/40 SPY/SHY, monthly | 9.30% | 11.24% | −20.05% | 0.847 | 0.464 |

The walk-forward headline uses the one-year step (252 trading days) and the probability buffer below. The half-year step is reported beside it. Neither was tuned after seeing the result.

## What the design enforces

1. **No look-ahead in estimation or inference.**
   - Parameters for the static model are fit only through 2017. Out-of-sample evaluation starts on 2018-01-02.
   - The requested sample starts in 2000, but the aligned panel starts on **2002-07-30**, because SHY has no earlier history. After rolling features are available, the in-sample fit runs from 2002-08-13 to 2017-12-29.
   - Out-of-sample regimes come from a causal forward filter, `P(state_t | observations through t)`. The code does not use Viterbi `model.predict()` on the full test path.
   - `StandardScaler` is fit only on the training sample. Walk-forward refits the scaler inside each 10-year training window.
   - The signal known after the close on day `t` is applied to the return of day `t+1` (`shift(1)`).

2. **Cross-asset rotation with a defensive healthcare sleeve.**
   - State 0, low-volatility bull: 100% SPY.
   - State 1, high-volatility sideways: 50% SPY + 50% XLV.
   - State 2, crisis: 100% SHY.

3. **Empirical findings that match the computed series.**
   - **Tail protection in the two large crises.** From 2007-10-09 to 2009-03-09, SPY fell 54.8% and the static HMM fell 20.2%. In calendar 2008, maximum drawdown was −47.1% for SPY and −16.1% for the static HMM. From 2020-02-20 to 2020-03-23, SPY fell about 33.7% and the static HMM about 3.1%. The full-sample maximum drawdown was −55.2% for SPY and −23.7% for the static HMM, close to half.
   - **In-sample risk-adjusted improvement, not out-of-sample dominance.** In-sample, the static HMM had CAGR 9.34%, max drawdown −23.70%, and Sharpe 0.802, versus SPY 9.58%, −55.19%, and 0.586. Out of sample, the drawdown reduction remained, but Sharpe and Calmar were below both SPY and 60/40.
   - **A “crisis-memory” hypothesis, stated as a hypothesis.** The 10-year walk-forward window used for calendar 2020 starts on 2009-12-29, so the 2008–09 crisis is no longer in that training window. In 2020 the step-252 buffered strategy was in SHY on 64.8% of days, versus 31.6% of days in the static crisis state. April–December 2020: SPY +46.9%, static HMM +19.2%, step-252 buffered walk-forward +3.7%. This is consistent with the rolling model staying defensive longer after the crash. It is not a separately identified causal test, and 2022 does not show the same gap: crisis or SHY time was about 37.8% for the static model and 35.5% for the step-252 buffered walk-forward.
   - **The niche is drawdown control, not absolute-return alpha.** On this unlevered long-only overlay, 2018–2026 SPY buy-and-hold had the highest CAGR. The static HMM’s out-of-sample case is a smaller drawdown and lower volatility, not a higher Sharpe than SPY.

## Walk-forward rules

| Setting | Choice |
|---|---|
| Training window | 2,520 trading days ending the day before each test block |
| Step | 126 trading days (18 refits) and 252 trading days (9 refits) |
| Scaler | Refit on the current training window only |
| State alignment | Ascending mean of `vol_10` on the training window: 0 low-vol bull, 1 high-vol sideways, 2 crisis. The return-standard-deviation ordering agreed in all 27 windows. |
| Inference | Causal forward filter from the start of that window’s training sample through the test block |
| Buffer | If `p_crisis > 0.65`, 100% SHY; else if `p_sideways > p_bull`, 50% SPY + 50% XLV; else 100% SPY |
| Threshold | 0.65, fixed, not tuned |
| Lag and cost | `shift(1)`; 0.10% × one-way turnover, turnover = `0.5 × Σ|Δw|` |

Diagnostics, not the headline: hard argmax with the original three-way map, and a buffer that holds 100% SPY whenever `p_crisis ≤ 0.65`. The SPY-only buffer earned more than the headline buffer (step 252 CAGR 6.12%) but still trailed the static HMM, and its drawdown was larger (−26.20%).

The 0.65 buffer barely changed turnover. On the step-252 path, days where crisis was the argmax but `p_crisis ≤ 0.65` numbered 12. Average daily turnover was 0.0498 with the buffer and 0.0511 with argmax, versus 0.0460 for the static HMM.

## Directory

```text
regime-aware-alpha/
├── README.md
├── requirements.txt
├── run_all.sh
├── data/
│   ├── .gitkeep
│   ├── market_data.csv              # aligned snapshot used for the reported figures
│   └── extension_after_20260717.csv # dividend-adjusted tail, 2026-07-20 to 2026-12-01
├── src/
│   ├── 01_data_loader.py
│   ├── 02_features.py
│   ├── 03_hmm_model.py
│   ├── 04_backtest.py
│   └── 05_walkforward.py
├── results/
│   ├── full_vs_oos_nav.png
│   ├── wf_comparison_nav.png
│   └── ...
├── article/
│   └── empirical_findings.md
└── reports/
    ├── report_zh.md
    └── report_en.md
```

`data/market_data.csv` is kept because Yahoo Finance was rate-limited on the machine that produced these figures, and the 2026 tail is a documented splice. A fresh download can differ from this snapshot. The 12 MB fallback parquet is not part of the repository; the loader downloads it if Yahoo fails and the file is absent.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` runs the loader, features, static HMM, static backtest, and walk-forward script, then copies the two display figures to `results/full_vs_oos_nav.png` and `results/wf_comparison_nav.png`.

To reproduce the published numbers exactly, keep the cached `data/market_data.csv`. If the loader runs and Yahoo or the mirror returns a different history, rerun the later stages on that new file and expect small differences.

## Limitations

1. Features use the same close that defines the signal. `shift(1)` delays execution, but the crash day that flips the state is still held with the previous weights.
2. Adjusted prices are revised by later dividends, so they are not a point-in-time unadjusted series.
3. One HMM seed, `random_state=42`.
4. The cost model is stylized: 10 bp times one-way turnover. It is not a measured broker fill.
5. Yahoo was blocked here. History through 2026-07-17 is a yfinance adjusted-price mirror; 2026-07-20 through 2026-12-01 is Nasdaq closes with cash dividends added back, and CBOE VIX.
6. SHY is a 1–3 year Treasury ETF, not cash.
7. Walk-forward retraining did not improve the out-of-sample result under these fixed rules.

## License

Research and educational code. Not investment advice.
