# Prop Killer — Institutional Futures Prop Trading Engine (`P1: H3 + H4 + H5`)

[![Asset](https://img.shields.io/badge/Asset-CME%20MNQ%20Futures%20($2/pt)-blue?style=for-the-badge)](data/)
[![Prop Firms](https://img.shields.io/badge/Targets-LucidFlex%20%7C%20LucidPro%20%7C%20Tradeify%2050K-orange?style=for-the-badge)](reports/FINAL_PRODUCTION_REPORT.md)
[![Execution](https://img.shields.io/badge/Execution-Pessimistic%20Stop--First%20($4.48%20RT)-red?style=for-the-badge)](engine/pessimistic_sim.py)
[![Tests](https://img.shields.io/badge/Tests-13%2F13%20PASS%20(Zero%20Lookahead)-success?style=for-the-badge)](tests/)

**Prop Killer** is an institutional-grade, strictly causal intraday quantitative futures trading system for **CME Micro E-mini Nasdaq-100 (`MNQ`)**, engineered specifically for EOD Trailing Drawdown prop-firm accounts (**Lucid Trading `LucidFlex` / `LucidPro` $50K** and **Tradeify `$50K Growth`**).

> **Start Here for Automation & Deployment:** Read [`TODO.md`](TODO.md) for the complete step-by-step engineering, Chicago Windows VPS, NinjaTrader 8, `Sim101` shadow-audit, and prop-challenge launch checklist.  
> **Full Quantitative Report & Audit:** Read [`reports/FINAL_PRODUCTION_REPORT.md`](reports/FINAL_PRODUCTION_REPORT.md).

---

## 1. Repository Structure

```text
├── TODO.md                                         # Complete automation, VPS, NT8 & prop launch checklist
├── README.md                                       # Project overview & quickstart
├── docs/
│   └── VPS_DEPLOYMENT_RUNBOOK.md                   # Chicago Windows VPS hardening, NTP, NSSM & NT8 setup
├── reports/
│   └── FINAL_PRODUCTION_REPORT.md                  # Master 8.9y report, forensic audit, correlation & MC tables
├── data/
│   ├── databento_pipeline.py                       # Databento CME GLBX.MDP3 continuous contract pipeline
│   └── session_preprocessor.py                     # Causal ATR_14, noise bands, CME 2026-27 holidays & rollover guard
├── strategies/
│   ├── base_strategy.py                            # Standardized TradeSignal / CompletedTrade / BaseStrategy
│   ├── h3_noise_band_momentum.py                   # [FROZEN] 10:15-13:30 Zarattini Noise-Band Breakout + Bull-Trap Guard
│   ├── h4_letf_1500_rebalance.py                   # [FROZEN] 15:00 LETF Rebalance + Triple Alignment + 0DTE Pin Filter
│   ├── h5_eu_close_continuation.py                 # [NEW] 11:30 ET European Cash Close Continuation (Non-H3 Zero-Overlap)
│   └── portfolio_orchestrator.py                   # Multi-alpha combiner & 7-tier State-Pure precomputation
├── engine/
│   ├── pessimistic_sim.py                          # Stop-First intra-bar simulator ($2.48 comm + 0.50 pt/fill slip)
│   ├── tradeify_rules.py                           # EOD trailing drawdown, $52,100 floor lock & risk tiers
│   ├── monte_carlo.py                              # Stationary block-bootstrap prop-challenge Monte Carlo engine
│   ├── quant_stats.py                              # Econometric suite (Sharpe, DSR, PSR, Hansen SPA, WFE, Runs, EVT)
│   └── state_persistence.py                        # Per-account atomic JSON state isolation & clean Funded reset
├── execution/
│   ├── TradeifyExecutionManager.cs                 # NinjaTrader 8 C# unmanaged strategy (broker stops, EOD retry loop)
│   ├── webhook_server.py                           # Local FastAPI bridge (127.0.0.1, X-API-KEY, 35d warmup, RTH VWAP)
│   ├── symbol_mapper.py                            # Bidirectional CME <-> NT8 mapper & DST timestamp normalizer
│   └── alerts.py                                   # Non-blocking Telegram / Discord operational alert dispatcher
├── scripts/
│   ├── reset_account_phase.py                      # Clean Evaluation -> Funded state archive & reset CLI
│   └── shadow_audit_diff.py                        # 5-day Sim101 live-vs-backtest 0-drift reconciliation CLI
├── experiments/
│   ├── lucid_tradeify_mc.py                        # Unified Tradeify / LucidFlex / LucidPro 10,000-trial MC simulator
│   └── run_phase10_lucid_tradeify_benchmark.py     # Reproducible P0 vs P1 vs P2 full benchmark & friction stress test
└── tests/
    ├── test_forensic_data_integrity.py             # Raw data, zero-lookahead future perturbation & Stop-First tests
    ├── test_h5_eu_close.py                         # H5 causality, early-close holiday & bull-trap unit tests
    └── test_live_hardening.py                      # Symbol mapping, DST timestamps, state isolation & shadow audit tests
```

---

## 2. Headline Verified Performance (`P1: Zero-Overlap H3 + H4 + H5 Non-H3`)

Evaluated across **8.9 years (`2018–2026` | `2,246` CME sessions | `2,546,537` 1m bars)** under pessimistic Stop-First execution (`$4.48/MNQ RT`):

- **Backtest:** `921` trades | `38.2%` active days | **All PF `1.59`** | **OOS PF (2023–2026) `1.80`** | **0DTE Era (2024–2026) PF `2.16`** | **2022 Bear PF `2.17`** | **Cal. Sharpe `1.29`** | **Hansen SPA `t = 3.86` ($p < 10^{-4}$)** | **WFE `210.0%`**
- **Extreme Friction Stress (`1.00 pt/fill` = `$6.48/MNQ RT`):** **`PF = 1.52`**
- **True Orthogonality inside `P1`:** `Corr(H3, H5_NonH3) = -0.002`, `Corr(H4, H5_NonH3) = -0.008`, `Corr(H3, H4) = +0.140`
- **10,000-Trial State-Pure Monte Carlo (3-Payout LTV per Ticket):**
  - **LucidFlex $50K (`$95`):** `65.7%` 250d Pass | `55.9%` Uncond. 1st Payout (`115d` med. funded) | **`+$2,263.91` LTV Net EV (`+2,383%` ROI)**
  - **Tradeify $50K Growth (`$87`):** `72.8%` 250d Pass | `60.4%` Uncond. 1st Payout (`135d` med. funded) | **`+$1,832.70` LTV Net EV (`+2,107%` ROI)**
  - **LucidPro $50K (`$126`):** `72.8%` 250d Pass | `58.1%` Uncond. 1st Payout (`166d` med. funded) | **`+$2,413.15` LTV Net EV (`+1,915%` ROI)**

---

## 3. Quickstart Commands

```powershell
# 1. Run full automated verification & zero-lookahead forensic test suite (13 tests)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Reproduce full 8.9y P0 vs P1 vs P2 benchmark & Tradeify/Lucid Monte Carlo
.\.venv\Scripts\python.exe experiments/run_phase10_lucid_tradeify_benchmark.py

# 3. Start local production webhook & risk dispatcher (Windows VPS)
.\.venv\Scripts\python.exe execution/webhook_server.py
```
