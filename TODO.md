# Prop Killer — End-to-End Automation, Deployment & Prop Challenge Launch `TODO.md`

> **Purpose:** Complete technical & operational handoff checklist to turn this verified quantitative strategy repository (`P1: Zero-Overlap H3 + H4 + H5 Non-H3`) into a **live, unattended, automated futures prop-trading system** on **Lucid Trading (`LucidFlex` / `LucidPro` $50K)** or **Tradeify (`$50K Growth`)**.

---

## 0. CRITICAL RULES — READ FIRST (DO NOT VIOLATE!)

1. **ZERO-OVERFITTING / SIGNAL CODE FREEZE:**
   **DO NOT modify any alpha thresholds, lookbacks, entry windows, or stop-loss formulas** inside:
   - [`strategies/h3_noise_band_momentum.py`](strategies/h3_noise_band_momentum.py) (`K_d=1.10`, `10:15–13:30 NY`, Surgical Bull-Trap Guard)
   - [`strategies/h4_letf_1500_rebalance.py`](strategies/h4_letf_1500_rebalance.py) (`15:00:00 NY`, Triple Alignment, 0DTE 50pt Pin Filter)
   - [`strategies/h5_eu_close_continuation.py`](strategies/h5_eu_close_continuation.py) (`11:30:00 NY`, `0.40 ATR`, `0.70/0.30 RangePos`, **Non-H3 Days Only!**)
2. **WINDOWS-ONLY EXECUTION REQUIREMENT:**
   NinjaTrader 8 (`execution/TradeifyExecutionManager.cs`) is a **Windows-only .NET/WPF application**. Do **NOT** deploy NT8 onto a Linux/Ubuntu VPS (such as Scaleway Linux). Both NinjaTrader 8 and `execution/webhook_server.py` must run locally on the **same Chicago Windows Server VPS** (`127.0.0.1` loopback, `< 2ms` to CME).
3. **PROP-FIRM COMPLIANCE MANDATES (LUCID & TRADEIFY):**
   - **NO Cross-Account or Intra-Account Hedging:** Never hold Long MNQ and Short MNQ simultaneously on any accounts.
   - **NO Commercial/Identical Multi-Firm Mirroring (Tradeify rule):** Pick **ONE** primary prop firm first (recommended: **LucidFlex $50K** or **Tradeify $50K Growth**). Do not run identical mirrored bot trades across competing prop firms at the same time.
   - **Minimum Hold Time:** Tradeify requires `> 50%` of trades & profits held `> 10s`; Lucid requires `> 50%` `> 5s`. Our strategies average `> 60–90 min` — keep the 10-second watchdog enabled.
   - **Intraday Only:** Mandatory hard flatten by **`15:44:00 ET`** (and **`12:58:00 ET`** on CME early-close holidays).

---

## PHASE 1: LIVE AUTOMATION CODE WIRING (Engineering Tasks)

All offline backtesting, state persistence, symbol mapping, alerts, and NT8 order-management primitives are built and tested (`pytest`: 13/13 PASS). Complete these **4 remaining live-wiring tasks** to close the real-time loop:

- [ ] **1.1 Wire `H5` (Zero-Overlap Non-H3) into `strategies/portfolio_orchestrator.py`:**
  - Import `H5EUCloseContinuation` alongside `H3` and `H4`.
  - Enforce the `P1: Zero-Overlap` rule: emit `H5` at `11:30:00 NY` **strictly if `H3` has NOT fired today** (and `morning_pnl > -$300.0`).
  - Keep `H4` same-direction pyramiding at `15:00:00 NY` (allowed if `H3` or `H5` is open in the same direction with unrealized profit `>= $100` Eval / House-Money guard Funded).
- [ ] **1.2 Build the Live Bar-to-Signal Evaluator Loop in `execution/webhook_server.py`:**
  - Currently `POST /bar_close` normalizes NT8 close-timestamps, maintains the 35-session warmup, and updates live RTH `VWAP`, while `POST /webhook/signal` handles risk checks + NT8 IPC dispatch.
  - Connect them directly inside `POST /bar_close`:
    - Maintain a rolling causal 1m DataFrame for the current RTH session + causal daily features (`ATR_14`, `SMA(ATR_14, 20)`, `PrevClose`, `PrevHigh`, 14-day Zarattini noise bands computed strictly from the 35+ warmup sessions).
    - Every closed **5-minute bar** between `10:15` and `13:30 NY`: run `H3.evaluate_session(...)`.
    - On the **`11:29` bar close (`11:30:00 NY`)**: if `H3` did not fire today, run `H5.evaluate_session(...)`.
    - On the **`15:00` bar close (`15:01:00 NY`)**: run `H4.evaluate_session(...)`.
    - When any signal fires, compute State-Pure MNQ contract sizing from `state/tradeify_<ACCOUNT_ID>.json` and pass directly into `receive_alpha_signal()` -> NT8 IPC (`127.0.0.1:8766` + pending signal JSON).
- [ ] **1.3 Add `H5` Leg & Prop-Firm Profile Support in `execution/TradeifyExecutionManager.cs`:**
  - Add `"H5"` to the `ActiveLeg` dictionary alongside `"H3"` and `"H4"` (tagged broker stop `SL_H5_<sigId>`).
  - Add a configurable `PropProfile` enum input in NinjaTrader 8:
    - `TRADEIFY_GROWTH`: Eval daily cap = None (`$53,015` Pass-on-Touch); Funded daily profit trigger = `$880` / hard cap = `$920` (35% consistency).
    - `LUCID_FLEX`: Eval daily profit cap = **`$1,180`** (protects LucidFlex 40% eval consistency rule!); Funded daily profit cap = **Disabled / Uncapped** (0% Funded consistency rule!).
    - `LUCID_PRO`: Eval daily cap = None (`$53,015` Pass-on-Touch); Funded daily cap = `$1,380` (40% consistency) + `$52,100` payout buffer.
  - Ensure `OnBarUpdate()` pushes every closed 1-minute bar to `POST http://127.0.0.1:8765/bar_close` with the `X-API-KEY` header, AND sends a historical 35-session warmup batch on startup if the server needs fresh broker bars.
- [ ] **1.4 Add End-to-End Integration Test (`tests/test_live_loop_e2e.py`):**
  - Replay 1 historical signal day bar-by-bar into `POST /bar_close` using FastAPI `TestClient` and assert that `H3`, `H5`, and `H4` fire at the exact same minute and contract count as the offline backtest (0-second drift, 0-contract diff).

---

## PHASE 2: CHICAGO WINDOWS VPS PROVISIONING & HARDENING

*(Full PowerShell commands are already documented in [`docs/VPS_DEPLOYMENT_RUNBOOK.md`](docs/VPS_DEPLOYMENT_RUNBOOK.md).)*

- [ ] **2.1 Rent a Dedicated Windows Server VPS in Chicago (Equinix CH1/CH2/CH4):**
  - Minimum specs: **4 vCPU, 8–16 GB RAM, NVMe SSD, Windows Server 2022/2025** (NinjaTrader 8 + Python + Rithmic/Tradovate feed comfortably use 4–6 GB RAM).
  - Target CME latency: `< 2 ms` to Aurora/Chicago matching engine.
- [ ] **2.2 OS & Clock Hardening:**
  - Set Windows Timezone strictly to **`Eastern Standard Time` (`America/New_York`)**.
  - Configure `w32tm` Stratum-1 NTP polling (`time.google.com`, `time.nist.gov`) and verify `< 50 ms` phase offset (`w32tm /query /status`).
  - Lock Windows Update Active Hours (`08:00–18:00 EST`) and disable `NoAutoRebootWithLoggedOnUsers` so Windows never reboots mid-session.
- [ ] **2.3 Clone Repo, Configure `.env` & Install Python Service via NSSM:**
  - Clone `https://github.com/kovacsbarnabas0823-arch/Prop_killer.git` and install `.venv` (`pip install -r requirements.txt`).
  - Copy `.env.example` $\to$ `.env` and set:
    - Strong random `API_KEY` (must match NT8 C# input)
    - `HOST=127.0.0.1`, `PORT=8765`
    - `ALERT_TELEGRAM_TOKEN` + `ALERT_TELEGRAM_CHAT_ID` (and/or `ALERT_DISCORD_WEBHOOK_URL`)
  - Verify `data/nq_1m_resolved_cache.parquet` (or live 35-day warmup feed) is present.
  - Install `execution/webhook_server.py` as an auto-restarting Windows Service via **NSSM** (`PropKillerWebhook`).
  - Verify `GET http://127.0.0.1:8765/health` returns `"status": "healthy"`, `"warmup_complete": true`, and the correct front-month contract (`MNQ MM-YY`).

---

## PHASE 3: NINJATRADER 8 & BROKER CONNECTION SETUP

- [ ] **3.1 Install NinjaTrader 8 & Connect Broker Feed:**
  - Install NinjaTrader 8 Desktop on the Chicago Windows VPS.
  - Configure your **Rithmic** (Rithmic for NinjaTrader Brokerage) or **Tradovate** connection credentials.
  - Verify live CME Level-1 MNQ quotes are streaming with green connection status.
- [ ] **3.2 Compile & Attach `TradeifyExecutionManager.cs`:**
  - Copy `execution/TradeifyExecutionManager.cs` to `Documents\NinjaTrader 8\bin\Custom\Strategies\`.
  - Open NinjaScript Editor $\to$ press **F5 (Compile)** $\to$ verify **0 errors**.
  - Open a **1-Minute Chart** of the active front-month MNQ contract (check via `python -c "from execution.symbol_mapper import get_active_nt8_contract; print(get_active_nt8_contract())"`).
  - Attach `TradeifyExecutionManager` on **`Sim101`** first! Set `AccountId`, `PropProfile`, `IsFundedAccount=false`, `RTCommissionPerMnq=2.48` (or exact Rithmic/Tradovate fee schedule), and `ApiKey`.

---

## PHASE 4: MANDATORY 5-DAY `Sim101` SHADOW-AUDIT BURN-IN (ZERO REAL RISK)

**DO NOT deploy real prop challenges until all 5 consecutive RTH sessions pass `Sim101` verification!**

- [ ] **4.1 Run 5 Full Consecutive RTH Sessions (`09:30–16:00 ET`) on `Sim101`:**
  - Export daily NT8 `Sim101` executions CSV + the day's 1-minute live bars CSV after `16:00 ET`.
- [ ] **4.2 Run Automated Reconciliation Every Day:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/shadow_audit_diff.py `
    --executions "path\to\Sim101_Executions.csv" `
    --bars "path\to\session_1m_bars.csv" `
    --account-id "Sim101" `
    --output "reports\SHADOW_AUDIT_DAY_X.md"
  ```
- [ ] **4.3 Acceptance Gate (All Must Be Green for 5/5 Days):**
  - [ ] **0-second timestamp drift** between Python signals and NT8 fills.
  - [ ] **100% match** on Direction (`BUY`/`SELL`), Strategy Tag (`H3`/`H4`/`H5`), and MNQ contract size.
  - [ ] **Average realized live slippage `< 0.75 pt`** (baseline model = `0.50 pt`, stress-tested to `1.00 pt`).
  - [ ] Native broker-resident `StopMarket` order confirmed visible in NT8 Orders Grid within `< 1s` of every entry fill.
  - [ ] Account 100% flat with zero working orders by `15:44:50 ET` every day.
  - [ ] Telegram/Discord alerts firing cleanly on fills, stops, and EOD reconciliation.

---

## PHASE 5: PROP CHALLENGE PURCHASING & MILESTONE-GATED SCALING

- [ ] **5.1 Select Primary Prop Firm & Budget (`3 to 5 Tickets` Recommended):**
  - **Option A — LucidFlex $50K** (`~$95/ticket`, `$0` activation, **0% Funded Consistency**, fastest funded payout `115d`, highest LTV ROI `+2,383%`): Reserve `$285–$475` for 3–5 tickets.
  - **Option B — Tradeify $50K Growth** (`~$87/ticket`, `$0` activation, 35% Funded Consistency, highest 1st-payout probability `60.4%`): Reserve `$261–$435` for 3–5 tickets.
  - *(Verify active rules directly on the firm's Help Center before checkout; never buy Take Profit Trader for bots.)*
- [ ] **5.2 Launch Account #1 (Milestone-Gated Rollout):**
  - Buy **1 Evaluation Account** first (do NOT buy all 5 on Day 1!).
  - Switch NT8 strategy from `Sim101` to Account #1 (`AccountId = "LUCID-50K-001"` or `"TRADEIFY-50K-001"`).
  - Let the bot run **100% hands-off** — never manually override stops or flatten early!
- [ ] **5.3 Scale to Accounts #2 – #5 Only on Milestones:**
  - Activate Account #2 only once Account #1 reaches Evaluation Tier 2 (`>= $50,800` equity) or passes into Funded mode.
  - Repeat up to 3–5 active accounts. Each account gets its own isolated JSON state file (`state/tradeify_<ACCOUNT_ID>.json`).

---

## PHASE 6: LIVE OPERATIONS, PHASE TRANSITION & PAYOUT EXTRACTION

- [ ] **6.1 Evaluation $\to$ Funded Transition (CRITICAL — Prevent HWM Leakage!):**
  - When Account #1 hits `$53,015.00` (Pass-on-Touch) and the firm activates your Funded account, **NEVER** carry over the `$53,015` HWM into Funded mode!
  - Run the clean reset utility:
    ```powershell
    .\.venv\Scripts\python.exe scripts/reset_account_phase.py --account-id LUCID-50K-001
    ```
  - Verify `state/tradeify_LUCID-50K-001.json` shows `account_phase = "FUNDED"`, `current_equity = 50000.0`, `eod_hwm = 50000.0`, `liquidation_floor = 48000.0`, `is_floor_locked = false`.
  - Toggle `IsFundedAccount = True` in NinjaTrader 8 and re-enable.
- [ ] **6.2 Weekly Friday Reconciliation (5 minutes after 17:00 ET):**
  - Compare the prop firm dashboard's Cash Balance & Trailing Floor against `state/tradeify_<ACCOUNT_ID>.json` (must match within `±$5` commission delta).
  - Verify `logs/webhook_stderr.log` has zero unhandled exceptions.
- [ ] **6.3 Quarterly CME Rollover Checklist (2nd Thursday of Mar / Jun / Sep / Dec):**
  - Roll the NinjaTrader 8 chart instrument to the new front-month contract (`MNQ 03-YY`, `06-YY`, `09-YY`, `12-YY`).
  - Confirm `execution/symbol_mapper.py` matches the chart contract and that the Rollover Gap Guard has prior-day bars for the new contract (otherwise skip rollover morning automatically).
- [ ] **6.4 Funded Payout Extraction:**
  - **LucidFlex $50K:** Once `is_floor_locked == True` (`$50,100` static floor), `qualifying_days >= 5` (`>= +$150/day`), and balance `>= $52,660`, request `50%` of profit (up to `$2,000` gross / `$1,800` net) while keeping at least `$51,100` (`$1,000` static cushion above `$50,100`).
  - **Tradeify $50K Growth:** Once `qualifying_days >= 5`, consistency `<= 35%`, and balance `>= $52,660`, request `$1,500` gross (`$1,350` net), leaving `$51,160` (`$1,060` static cushion above `$50,100`).
  - Continue trading the surviving static-floor account for Payouts #2 and #3 with **$0 additional evaluation fee**!
