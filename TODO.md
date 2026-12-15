# Prop Killer — Master Automation, Deployment & Multi-Account Launch `TODO.md`

> **Target Audience:** Human Systems Engineer **AND AI Coding Agents** (Cursor, Antigravity, Claude Code, Windsurf, Copilot).  
> **Mission:** Turn this forensically verified quantitative futures strategy repository (`P1: Zero-Overlap H3 + H4 + H5 Non-H3`) into a **live, unattended, multi-account automated prop-trading engine** for **Lucid Trading (`LucidFlex` / `LucidPro` $50K)** or **Tradeify (`$50K Growth`)**.

---

## 🤖 CRITICAL: AI CODING AGENT & DEVELOPER GUARDRAILS (READ BEFORE EDITING ANY FILE!)

If you are an **AI coding assistant / agent** working in this repository, you **MUST** obey these hard invariants on every single task:

1. **DO NOT TOUCH FROZEN ALPHA PARAMETERS (ZERO-OVERFITTING CODE FREEZE):**
   NEVER modify signal thresholds, lookbacks, entry windows, indicators, or stop-loss formulas inside:
   - [`strategies/h3_noise_band_momentum.py`](strategies/h3_noise_band_momentum.py) (`K_d=1.10`, `10:15–13:30 NY`, Surgical Bull-Trap Guard)
   - [`strategies/h4_letf_1500_rebalance.py`](strategies/h4_letf_1500_rebalance.py) (`15:00:00 NY`, Triple Alignment, 0DTE 50pt Pin Filter)
   - [`strategies/h5_eu_close_continuation.py`](strategies/h5_eu_close_continuation.py) (`11:30:00 NY`, `0.40 ATR`, `0.70/0.30 RangePos`, **Non-H3 Days Only!**)
   - [`engine/tradeify_rules.py`](engine/tradeify_rules.py) (Bounded Risk-Parity tiers & EOD floor lock math)
2. **MANDATORY REGRESSION GATE AFTER EVERY EDIT:**
   Run `pytest -v` after **every** code change. All tests (currently **13/13**, including the zero-lookahead future-perturbation test in [`tests/test_forensic_data_integrity.py`](tests/test_forensic_data_integrity.py)) **MUST PASS 100%**.
3. **NEVER INTRODUCE LOOKAHEAD OR TIMESTAMP DRIFT:**
   - Python/Parquet historical bars use **bar-OPEN timestamps** (`10:15:00` covers `10:15:00–10:19:59`).
   - NinjaTrader 8 uses **bar-CLOSE timestamps** (`10:20:00` for that same bar). Always use `normalize_nt8_bar_timestamp()` in [`execution/symbol_mapper.py`](execution/symbol_mapper.py).
   - `VWAP_RTH` **MUST** reset strictly at **`09:30:00 America/New_York`** (never Globex 18:00 VWAP).
   - Warmup **MUST** load `>= 35` clean RTH sessions before enabling live entries (required for 14d noise bands, 14d `ATR`, and `SMA(ATR_14, 20)`).
4. **HARD PROP-FIRM COMPLIANCE INVARIANTS (INSTANT BAN IF VIOLATED):**
   - **ZERO Hedging:** Never hold opposing Long and Short MNQ positions simultaneously within one account OR across multiple accounts.
   - **Broker-Resident Hard Stop-Loss:** Every filled entry **MUST** immediately submit a native server-side `StopMarket` order on Rithmic/Tradovate servers (disconnect/crash protection). Software 5m VWAP trailing stops only tighten or exit earlier.
   - **Idempotency:** Every order payload must carry a deterministic `signal_id` cached in per-account JSON state (`state/tradeify_<ACCOUNT_ID>.json`) so retries never double-fill.
   - **Mandatory Intraday Flatten:** 100% flat with zero working orders by **`15:44:00 ET`** (and **`12:58:00 ET`** on CME early-close holidays).
   - **Minimum Hold Duration:** Tradeify requires `>50%` trades & profit `>10s`; Lucid requires `>50%` `>5s`. Keep the 10-second duration watchdog active.
   - **NO Secrets in Git:** Never commit `.env`, API keys, SSH `.pem` keys, or broker passwords.

---

## 1. ARCHITECTURAL DECISION: NINJATRADER 8 (OVER RITHMIC) vs. DIRECT RITHMIC API (LINUX)

> **Important Distinction:** **Rithmic** is the broker/data execution rail (backend). **NinjaTrader 8** is a Windows frontend/strategy engine that connects *through* Rithmic (or Tradovate). The real choice is:
> - **Path A (RECOMMENDED — Fastest, Zero Conformance Risk):** **NinjaTrader 8 + Rithmic (or Tradovate)** on a **Chicago Windows Server VPS**
> - **Path B (Pure Python / Existing Linux Server):** **Direct Rithmic Protocol API (`async_rithmic`)** headless on your **existing Ubuntu Linux VPS**

| Criteria | **Path A: NinjaTrader 8 (via Rithmic/Tradovate)** ⭐ RECOMMENDED | **Path B: Direct Rithmic Protocol API (`async_rithmic`) on Linux** |
| :--- | :--- | :--- |
| **Runs on Existing Scaleway Ubuntu VPS?** | **NO** — NT8 is Windows-only (.NET/WPF). Needs a dedicated Windows VPS (`~$25–$45/mo`, Chicago `<2ms`). | **YES** — pure Python `asyncio` runs natively in an isolated Linux directory/systemd service (mind 4 GB RAM + EU `~90–120ms` latency!). |
| **Rithmic Conformance & `app_name` Blocker** | **ZERO BLOCKER** — NinjaTrader is already Rithmic-certified. Plug in Lucid/Tradeify Rithmic credentials and go. | **HIGH FRICTION RISK** — Direct `R \| Protocol API` on live/prop servers often requires Rithmic conformance testing & an approved 4-char `app_name` prefix, and some prop firms restrict raw custom APIs on Evaluation tiers. **MUST verify with Lucid/Tradeify support BEFORE building!** |
| **Existing Code Readiness in This Repo** | **~85% READY** — [`execution/TradeifyExecutionManager.cs`](execution/TradeifyExecutionManager.cs), [`execution/webhook_server.py`](execution/webhook_server.py), [`execution/symbol_mapper.py`](execution/symbol_mapper.py), and [`scripts/shadow_audit_diff.py`](scripts/shadow_audit_diff.py) are already built & tested. | **0% BUILT** — Requires writing a brand-new `async_rithmic` adapter managing 4 separate WebSocket plants (`TICKER_PLANT`, `ORDER_PLANT`, `HISTORY_PLANT`, `PNL_PLANT`), reconnects, heartbeats, and bracket/OCO stop logic from scratch. |
| **Paper / Burn-In Simulator** | Built-in **`Sim101`** with live Rithmic feed + automated `shadow_audit_diff.py` CSV export. | Requires building custom paper-fill simulator or using Rithmic Test credentials (different gateway URI). |
| **First-Time Legal Agreement Catch** | Sign once in NT8 / `R\|Trader Pro` on the same Windows VPS. | **STILL requires a Windows PC/VM once** to log into desktop **`R \| Trader Pro`** and sign CME exchange & non-professional data agreements (API logins silently fail until signed!). |
| **Execution Latency** | **`< 2 ms`** (Chicago Equinix Windows VPS). | **`~90–120 ms`** (Scaleway EU -> Chicago CME). Acceptable for 5m breakout/continuation (`H3`/`H4`/`H5`), though adds slight slippage on fast 11:30/15:00 candles. |

### Engineering Verdict:
- **Choose Path A (NinjaTrader 8 over Rithmic on a Chicago Windows VPS)** to go live **fastest and safest** with zero Rithmic conformance surprises and full reuse of the hardened C# execution engine.
- **Only choose Path B (`async_rithmic` on existing Ubuntu Linux VPS)** if: (1) Lucid/Tradeify support explicitly confirms in writing that raw `R | Protocol API` / `async_rithmic` is permitted on your Evaluation & Funded accounts without paid conformance, (2) you isolate it strictly from other bots on the 4 GB Scaleway VPS (separate `/opt/prop_killer`, `.venv`, systemd service, memory limit `< 1.2 GB`), and (3) you still sign CME agreements first in `R | Trader Pro`.

---

## 2. MULTI-ACCOUNT SCALING ARCHITECTURE (1 $\to$ 3 $\to$ 5 CONCURRENT ACCOUNTS)

Running **3 to 5 simultaneous accounts** on `P1 (H3 + H4 + H5 Non-H3)` is mathematically compelling (**expected 3-payout net cash: `+$9,164` on 5x Tradeify Growth or `+$11,320` on 5x LucidFlex**), **IF AND ONLY IF** engineered properly:

1. **USE MILESTONE-GATED PARALLEL SCALING (DO NOT START 5 FRESH ACCOUNTS ON DAY 1):**
   - Start **Account #1** on Day 1.
   - Activate **Account #2** only when Account #1 hits Evaluation Tier 2 (`>= $50,800`) or passes into Funded mode.
   - Repeat up to **3–5 active accounts**. This prevents a single 2-week choppy regime from causing simultaneous Tier-1 drawdowns across all 5 fresh accounts.
2. **PER-ACCOUNT STATE-PURE DYNAMIC SIZING (NEVER DUMB 1:1 FIXED CONTRACT COPYING!):**
   - Every account has its own isolated state file: `state/tradeify_<ACCOUNT_ID>.json`.
   - When a signal fires (`H3`, `H4`, or `H5`), the engine computes contract size **independently per account** based on that account's own phase, equity, and trailing buffer (e.g., Account #1 in Funded Pre-Lock trades `2 MNQ` while Account #2 in Eval Tier 3 trades `4–5 MNQ`).
3. **ONE SHARED MARKET-DATA FEED -> N ACCOUNT ORDER DISPATCHERS:**
   - Never open 5 separate Rithmic `TICKER_PLANT` market-data streams from 5 processes (Rithmic's Order Plant Guardian will throttle/lock the login).
   - Consume **1 single MNQ 1m bar feed**, evaluate `H3`/`H4`/`H5` **once**, and fan out per-account sized orders across all active accounts (all strictly in the **same direction** — zero hedging!).
4. **SINGLE-FIRM FOCUS FIRST:**
   - Scale 1 $\to$ 5 accounts within **ONE** primary prop firm first (e.g., **LucidFlex $50K** *or* **Tradeify $50K Growth**). Tradeify explicitly prohibits mirroring identical bot trades concurrently across external competing prop firms.

---

## PHASE 1: LIVE AUTOMATION CODE WIRING (AI Agent / Developer Tasks)

Complete these engineering tasks before deploying to any server:

- [ ] **1.1 Wire `H5` (Zero-Overlap Non-H3) into `strategies/portfolio_orchestrator.py`:**
  - Import `H5EUCloseContinuation` alongside frozen `H3` and `H4`.
  - Enforce **`P1: Zero-Overlap`**: emit `H5` at `11:30:00 NY` **strictly if `H3` has NOT fired today** (and `morning_pnl > -$300.0`).
  - Keep `H4` same-direction pyramiding at `15:00:00 NY` (allowed if `H3` or `H5` is open in the same direction with unrealized profit `>= $100` Eval / House-Money guard Funded).
- [ ] **1.2 Close the Live Bar-to-Signal Loop in `execution/webhook_server.py`:**
  - Inside `POST /bar_close`, maintain the causal rolling RTH 1m DataFrame + causal daily features (`ATR_14`, `SMA(ATR_14, 20)`, `PrevClose`, `PrevHigh`, 14d Zarattini envelopes from `>= 35` warmup sessions).
  - Trigger real-time signal evaluation on exact bar closes:
    - Every 5m bar close `10:15–13:30 NY` $\to$ `H3.evaluate_session(...)`
    - At `11:29` bar close (`11:30:00 NY`) $\to$ `H5.evaluate_session(...)` (only if `H3` did not fire today!)
    - At `15:00` bar close (`15:01:00 NY`) $\to$ `H4.evaluate_session(...)`
  - **Multi-Account Fan-Out:** Loop over an active accounts registry (`ACTIVE_ACCOUNTS` in `.env` / config JSON), compute each account's State-Pure MNQ contract size from its own `state/tradeify_<ACCOUNT_ID>.json`, enforce per-account consistency/barrier limits, and dispatch orders with unique `signal_id`s (`{YYYYMMDD}_{STRAT}_{DIR}_{ACCOUNT_ID}`).
- [ ] **1.3 Execution Adapter — Choose Path A OR Path B:**
  - **If Path A (NinjaTrader 8 over Rithmic/Tradovate — Recommended):**
    - Update [`execution/TradeifyExecutionManager.cs`](execution/TradeifyExecutionManager.cs):
      - Add `"H5"` to `ActiveLeg` dictionary with tagged server-side stop `SL_H5_<sigId>`.
      - Add configurable `PropProfile` enum:
        - `LUCID_FLEX`: Eval daily profit cap = **`$1,180`** (40% eval consistency); Funded daily cap = **Uncapped** (0% funded consistency!).
        - `LUCID_PRO`: Eval daily cap = None (`$53,015` Pass-on-Touch); Funded daily cap = **`$1,380`** (40% consistency) + `$52,100` payout buffer.
        - `TRADEIFY_GROWTH`: Eval daily cap = None (`$53,015` Pass-on-Touch); Funded daily profit trigger = **`$880`** / ceiling = **`$920`** (35% consistency).
      - Ensure `OnBarUpdate()` pushes every closed 1m bar to `POST http://127.0.0.1:8765/bar_close` with `X-API-KEY`.
  - **If Path B (Headless Direct Rithmic via `async_rithmic` on Ubuntu Linux):**
    - First obtain written confirmation from Lucid/Tradeify support that custom `R | Protocol API` (`async_rithmic`) is permitted on Evaluation & Funded accounts and obtain required `system_name`, gateway `uri`, and `app_name` prefix.
    - Sign CME non-professional agreements once in Windows `R | Trader Pro`.
    - Create `execution/rithmic_adapter.py`: single `TICKER_PLANT` (1m bar aggregator -> `LiveBarManager`) + `HISTORY_PLANT` (35-day warmup) + `ORDER_PLANT` (immediate native bracket/StopMarket per leg + 15:43:30–15:44:50 EOD retry flatten loop) + `PNL_PLANT` (real-time equity, daily stop `-$600`, Pass-on-Touch `$53,015`, PropProfile caps) with automatic reconnect + Telegram/Discord disconnect alerts.
    - Decouple network event loop from indicator math so Rithmic heartbeats are never blocked.
- [ ] **1.4 End-to-End Integration Test (`tests/test_live_loop_e2e.py`):**
  - Replay a real historical multi-signal day bar-by-bar through the live ingestion endpoint and assert 0-second timestamp drift, 0-contract sizing diff, anti-hedging enforcement, and multi-account state isolation.
  - Run `pytest -v` and confirm **100% pass rate**.

---

## PHASE 2: SERVER PROVISIONING & HARDENING

- [ ] **2.1 If Path A — Chicago Windows Server VPS (Equinix CH1/CH2/CH4):**
  - Follow [`docs/VPS_DEPLOYMENT_RUNBOOK.md`](docs/VPS_DEPLOYMENT_RUNBOOK.md): 4 vCPU, 8–16 GB RAM, Windows Server 2022/2025, `< 2 ms` to CME.
  - Set timezone strictly to **`Eastern Standard Time` (`America/New_York`)**, configure `w32tm` Stratum-1 NTP (`< 50 ms` drift), lock Windows Update Active Hours (`08:00–18:00 EST`), install `webhook_server.py` as an auto-restarting **NSSM** Windows service.
- [ ] **2.2 If Path B — Existing Scaleway Ubuntu Linux VPS (Strict Isolation):**
  - Deploy strictly in an isolated directory (`/opt/prop_killer`) with its own Python `.venv` and `systemd` unit (`prop-killer.service` with `MemoryMax=1500M`, `Restart=always`, `RestartSec=5`) so it **never interferes with existing services (e.g. port `8903` / `polybot`)**.
  - Bind FastAPI strictly to `127.0.0.1:8765` (never expose port `8765` publicly!).
  - Verify `chrony` / `systemd-timesyncd` NTP drift `< 50 ms` (`timedatectl status`).
- [ ] **2.3 Configure `.env` & Operational Alerts:**
  - Set strong random `API_KEY`, `ALERT_TELEGRAM_TOKEN`, `ALERT_TELEGRAM_CHAT_ID` (and/or `ALERT_DISCORD_WEBHOOK_URL`).
  - Confirm `GET http://127.0.0.1:8765/health` returns `"status": "healthy"`, `"warmup_complete": true`, and the correct front-month contract (`MNQ MM-YY` / `MNQ<H/M/U/Z><YY>`).

---

## PHASE 3: MANDATORY 5-DAY `Sim101` / PAPER SHADOW-AUDIT BURN-IN (ZERO REAL RISK)

**HARD GATE: Do NOT attach real prop accounts until 5 consecutive RTH sessions pass with `Audit Status: PASS`!**

- [ ] **3.1 Run 5 Consecutive RTH Sessions (`09:30–16:00 ET`) on `Sim101` (or Rithmic Paper):**
  - Export daily executions CSV + 1m live bars CSV after `16:00 ET`.
- [ ] **3.2 Reconcile Daily Against the Frozen Offline Engine:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/shadow_audit_diff.py `
    --executions "path\to\Sim101_Executions.csv" `
    --bars "path\to\session_1m_bars.csv" `
    --account-id "Sim101" `
    --output "reports\SHADOW_AUDIT_DAY_X.md"
  ```
- [ ] **3.3 Burn-In Acceptance Criteria (All Must Be Green 5/5 Days):**
  - [ ] **0-second timestamp drift** between live fills and offline Python signals.
  - [ ] **100% match** on Direction (`BUY`/`SELL`), Strategy Tag (`H3`/`H4`/`H5`), and MNQ contract count.
  - [ ] **Average realized live slippage `< 0.75 pt`** (baseline model = `0.50 pt`, stress-tested up to `1.00 pt`).
  - [ ] Native broker-side `StopMarket` order confirmed working within `< 1s` of every entry fill.
  - [ ] Account 100% flat with zero working orders by `15:44:50 ET` every day.
  - [ ] Telegram/Discord alerts delivered cleanly for fills, stops, and EOD reconciliation.

---

## PHASE 4: PROP CHALLENGE PURCHASING, SCALING & LIVE OPERATIONS

- [ ] **4.1 Buy Account #1 (Reserve a 3–5 Ticket Budget = `$285–$475`):**
  - **LucidFlex $50K (`~$95`)** *(Highest ROI `+2,383%`, fastest 1st funded payout `115d`, 0% Funded Consistency)* **OR** **Tradeify $50K Growth (`~$87`)** *(Highest 1st-payout probability `60.4%`)*.
  - Always verify latest firm rules on the official Help Center before checkout. *(Never use Take Profit Trader — bots banned.)*
- [ ] **4.2 Milestone-Gated Multi-Account Rollout (1 $\to$ 3 $\to$ 5 Accounts):**
  - Run Account #1 **100% hands-off** (never manually override stops or flatten early!).
  - Activate Account #2 only when Account #1 reaches Evaluation Tier 2 (`>= $50,800`) or Funded status; repeat up to 3–5 active accounts.
- [ ] **4.3 Evaluation $\to$ Funded Clean Reset (CRITICAL — Prevent `$53,015` HWM Leakage!):**
  - Immediately upon passing Evaluation, run:
    ```powershell
    .\.venv\Scripts\python.exe scripts/reset_account_phase.py --account-id <ACCOUNT_ID>
    ```
  - Verify `state/tradeify_<ACCOUNT_ID>.json` resets to `FUNDED`, `$50,000` equity/HWM, `$48,000` floor, `is_floor_locked = false`, `qualifying_days_count = 0`. Switch `IsFundedAccount = True` in NT8 / config.
- [ ] **4.4 Weekly Maintenance & Quarterly CME Rollover:**
  - **Every Friday after 17:00 ET:** Reconcile prop firm dashboard Cash Balance & Trailing Floor vs. `state/tradeify_<ACCOUNT_ID>.json` (must agree within `±$5`).
  - **Quarterly Rollover (2nd Thursday of Mar / Jun / Sep / Dec):** Roll chart/feed instrument to the new front-month (`MNQH/M/U/Z`). Verify Rollover Gap Guard has prior-day bars for the new contract (otherwise skip rollover morning automatically).
- [ ] **4.5 Funded Payout Extraction & Static-Floor Compounding:**
  - **LucidFlex $50K:** Once `is_floor_locked == True` (`$50,100` static floor), `qualifying_days >= 5` (`>= +$150`), and balance `>= $52,660`, withdraw `50%` of profit (up to `$2,000` gross / `$1,800` net) while keeping `>= $51,100` (`$1,000+` static cushion).
  - **Tradeify $50K Growth:** Once `qualifying_days >= 5`, consistency `<= 35%`, and balance `>= $52,660`, withdraw `$1,500` gross (`$1,350` net), keeping `$51,160`.
  - Continue compounding surviving static-floor accounts for Payouts #2 and #3 with **$0 additional ticket fees**.
