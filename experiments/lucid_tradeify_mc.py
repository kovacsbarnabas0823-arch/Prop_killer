"""
experiments/lucid_tradeify_mc.py
Unified Dual-Prop-Firm State-Pure Stationary Block-Bootstrap Monte Carlo Engine:
  1. Tradeify $50K Growth   ($87 fee | 0% Eval Cons | 35% Funded Cons ($920 cap) | 5 qdays >= $150 | $1,500 gross / $1,350 net payout)
  2. LucidFlex $50K         ($95 fee | 40% Eval Cons ($1,180 cap) | 0% Funded Cons (UNCAPPED!) | 5 qdays >= $150 | up to $2,000 gross / $1,800 net, 50% profit rule)
  3. LucidPro $50K          ($126 fee | 0% Eval Cons | 40% Funded Cons ($1,380 cap on $3,600) | $52,100 post-payout buffer | $1,500-$2,500 gross payouts)

Uses identical Stationary Block-Bootstrap (10,000 trials, block_size=5, seed=42) and State-Pure Risk Tiers.
"""

from __future__ import annotations
from typing import Dict, Any, List
import numpy as np


def simulate_tradeify_trial(
    indices: List[int],
    tier_data: Dict[int, Dict[str, np.ndarray]],
    max_eval: int = 250,
    max_fund: int = 250,
    max_payouts: int = 3
) -> Dict[str, Any]:
    # Exact canonical Phase 9 Tradeify $50K Growth lifecycle
    e_bal, e_hwm, e_flr, e_flck = 50000.0, 50000.0, 48000.0, False
    passed, t_pass = False, None

    for t_idx, d in enumerate(indices[:max_eval]):
        prof = e_bal - 50000.0
        buf = e_bal - e_flr
        rem = 53015.0 - e_bal

        if 0.0 < rem < 350.0 or buf < 950.0:
            tier = 120
        elif prof < 800.0:
            tier = 170
        elif e_bal < 51900.0:
            tier = 250
        else:
            tier = 330

        mfe = tier_data[tier]["mfe"][d]
        mae = tier_data[tier]["mae"][d]
        pnl = tier_data[tier]["pnl"][d]

        if e_bal + mfe >= 53015.0:
            passed, t_pass = True, t_idx + 1
            break
        if e_bal + mae <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

        e_bal += pnl
        if e_bal > e_hwm:
            e_hwm = e_bal
        if e_hwm >= 52100.0:
            e_flck, e_flr = True, 50100.0
        elif not e_flck:
            e_flr = max(e_flr, e_hwm - 2000.0)

        if e_bal <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}
        if e_bal >= 53000.0:
            passed, t_pass = True, t_idx + 1
            break

    if not passed:
        return {"passed": False, "eval_days": max_eval, "breached_eval": False, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

    # Funded Phase (Tradeify: $920 daily cap for 35% consistency, $52,660 target, 5 qdays >= $150, $1,500 gross / $1,350 net)
    f_bal, f_hwm, f_flr, f_flck = 50000.0, 50000.0, 48000.0, False
    payouts, net_cash, qdays = 0, 0.0, 0
    target = 52660.0
    funded_days, first_pay_days = 0, None

    for d in indices[t_pass : t_pass + max_fund * max_payouts]:
        funded_days += 1
        buf = f_bal - f_flr
        tier = 90 if buf < 1050.0 else (165 if (not f_flck and f_hwm < 52100.0) else 245)

        mfe = tier_data[tier]["mfe"][d]
        mae = tier_data[tier]["mae"][d]
        raw_pnl = tier_data[tier]["pnl"][d]
        pnl = min(920.0, max(-600.0, raw_pnl))

        if qdays >= 4 and (f_bal + min(mfe, 920.0) >= target) and (mfe >= 160.0):
            payouts += 1
            net_cash += 1350.0
            if first_pay_days is None:
                first_pay_days = funded_days
            f_bal = target - 1500.0
            target = f_bal + 1500.0
            f_flck, f_flr, qdays = True, 50100.0, 0
            if payouts >= max_payouts:
                break
            continue

        if f_bal + mae <= f_flr:
            break

        f_bal += pnl
        if pnl >= 150.0:
            qdays += 1
        if f_bal > f_hwm:
            f_hwm = f_bal
        if f_hwm >= 52100.0:
            f_flck, f_flr = True, 50100.0
        elif not f_flck:
            f_flr = max(f_flr, f_hwm - 2000.0)
        if f_bal <= f_flr:
            break

        if f_bal >= target and qdays >= 5:
            payouts += 1
            net_cash += 1350.0
            if first_pay_days is None:
                first_pay_days = funded_days
            f_bal -= 1500.0
            target = f_bal + 1500.0
            f_flck, f_flr, qdays = True, 50100.0, 0
            if payouts >= max_payouts:
                break

    return {"passed": True, "eval_days": t_pass, "breached_eval": False, "payouts": payouts, "net_cash": net_cash, "funded_days": first_pay_days or funded_days}


def simulate_lucidflex_trial(
    indices: List[int],
    tier_data: Dict[int, Dict[str, np.ndarray]],
    max_eval: int = 250,
    max_fund: int = 250,
    max_payouts: int = 3
) -> Dict[str, Any]:
    """
    LucidFlex $50K Official Rules:
      - Eval: $3,000 target, $2,000 EOD trailing DD (locks at $50,100 when HWM >= $52,100),
              40% Eval Consistency Rule -> enforced via $1,180 daily profit cap in Eval.
      - Funded: 0% Consistency Rule (UNCAPPED winning days!), 5 qualifying days >= +$150,
                90/10 profit split, withdraw up to 50% of profit (capped at $2,000 gross / $1,800 net).
                To protect the locked $50,100 floor after withdrawal, we withdraw 50% of profit
                once balance >= $53,000 (withdraw $1,500 gross / $1,350 net, leaving $51,500 = $1,400 static cushion)
                or up to $2,000 gross / $1,800 net if balance >= $54,000!
    """
    e_bal, e_hwm, e_flr, e_flck = 50000.0, 50000.0, 48000.0, False
    passed, t_pass = False, None
    max_eval_day = 0.0

    for t_idx, d in enumerate(indices[:max_eval]):
        prof = e_bal - 50000.0
        buf = e_bal - e_flr
        rem = 53015.0 - e_bal

        if 0.0 < rem < 350.0 or buf < 950.0:
            tier = 120
        elif prof < 800.0:
            tier = 170
        elif e_bal < 51900.0:
            tier = 250
        else:
            tier = 330

        mfe = tier_data[tier]["mfe"][d]
        mae = tier_data[tier]["mae"][d]
        # Respect 40% eval consistency rule ($1,180 daily profit cap -> 1180/3000 = 39.3% <= 40%)
        raw_pnl = tier_data[tier]["pnl"][d]
        pnl = min(1180.0, raw_pnl)
        eff_mfe = min(1180.0, mfe)

        if e_bal + eff_mfe >= 53015.0 and max(max_eval_day, 53015.0 - e_bal) <= 0.40 * 3015.0:
            passed, t_pass = True, t_idx + 1
            break
        if e_bal + mae <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

        e_bal += pnl
        if pnl > max_eval_day:
            max_eval_day = pnl
        if e_bal > e_hwm:
            e_hwm = e_bal
        if e_hwm >= 52100.0:
            e_flck, e_flr = True, 50100.0
        elif not e_flck:
            e_flr = max(e_flr, e_hwm - 2000.0)

        if e_bal <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}
        # Must satisfy both profit >= $3,000 AND 40% consistency
        tot_prof = e_bal - 50000.0
        if tot_prof >= 3000.0 and max_eval_day <= 0.40 * tot_prof:
            passed, t_pass = True, t_idx + 1
            break

    if not passed:
        return {"passed": False, "eval_days": max_eval, "breached_eval": False, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

    # Funded Phase (LucidFlex: NO consistency cap! Uncapped upside!)
    f_bal, f_hwm, f_flr, f_flck = 50000.0, 50000.0, 48000.0, False
    payouts, net_cash, qdays = 0, 0.0, 0
    # Withdraw 50% of profit (max $2,000 gross) once balance >= $52,660 (keeping $1,230+ above locked $50,100 floor)
    target = 52660.0
    funded_days, first_pay_days = 0, None

    for d in indices[t_pass : t_pass + max_fund * max_payouts]:
        funded_days += 1
        buf = f_bal - f_flr
        tier = 90 if buf < 1050.0 else (165 if (not f_flck and f_hwm < 52100.0) else 245)

        mfe = tier_data[tier]["mfe"][d]
        mae = tier_data[tier]["mae"][d]
        raw_pnl = tier_data[tier]["pnl"][d]
        # NO consistency cap on LucidFlex Funded! Only internal -$600 daily risk stop!
        pnl = max(-600.0, raw_pnl)

        if f_bal + mae <= f_flr:
            break

        f_bal += pnl
        if pnl >= 150.0:
            qdays += 1
        if f_bal > f_hwm:
            f_hwm = f_bal
        if f_hwm >= 52100.0:
            f_flck, f_flr = True, 50100.0
        elif not f_flck:
            f_flr = max(f_flr, f_hwm - 2000.0)
        if f_bal <= f_flr:
            break

        # Payout eligibility: 5 qualifying days >= $150 AND balance >= target (50% profit rule, capped $2,000)
        if qdays >= 5 and f_bal >= target and f_flck:
            avail_profit = f_bal - 50000.0
            gross_w = min(2000.0, 0.50 * avail_profit)
            # Ensure post-withdrawal balance stays at least $51,100 ($1,000 cushion above $50,100 static floor)
            gross_w = min(gross_w, f_bal - 51100.0)
            if gross_w >= 500.0:
                payouts += 1
                net_cash += gross_w * 0.90
                if first_pay_days is None:
                    first_pay_days = funded_days
                f_bal -= gross_w
                target = max(52660.0, f_bal + 1500.0)
                qdays = 0
                if payouts >= max_payouts:
                    break

    return {"passed": True, "eval_days": t_pass, "breached_eval": False, "payouts": payouts, "net_cash": net_cash, "funded_days": first_pay_days or funded_days}


def simulate_lucidpro_trial(
    indices: List[int],
    tier_data: Dict[int, Dict[str, np.ndarray]],
    max_eval: int = 250,
    max_fund: int = 250,
    max_payouts: int = 3
) -> Dict[str, Any]:
    """
    LucidPro $50K Official Rules:
      - Eval: $3,000 target, $2,000 EOD trailing DD, 0% Eval Consistency (fastest pass!).
      - Funded: 40% Funded Consistency Rule, $52,100 post-payout buffer required.
                Target $53,600 for Payout #1 ($1,500 gross / $1,350 net, leaving $52,100 buffer)
                or $54,100 ($2,000 gross / $1,800 net). We target $53,600 (1st payout $1,500 gross)
                with $1,400 daily cap (<= 40% of $3,600 cycle profit).
    """
    e_bal, e_hwm, e_flr, e_flck = 50000.0, 50000.0, 48000.0, False
    passed, t_pass = False, None

    for t_idx, d in enumerate(indices[:max_eval]):
        prof = e_bal - 50000.0
        buf = e_bal - e_flr
        rem = 53015.0 - e_bal

        if 0.0 < rem < 350.0 or buf < 950.0:
            tier = 120
        elif prof < 800.0:
            tier = 170
        elif e_bal < 51900.0:
            tier = 250
        else:
            tier = 330

        mfe = tier_data[tier]["mfe"][d]
        mae = tier_data[tier]["mae"][d]
        pnl = tier_data[tier]["pnl"][d]

        if e_bal + mfe >= 53015.0:
            passed, t_pass = True, t_idx + 1
            break
        if e_bal + mae <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

        e_bal += pnl
        if e_bal > e_hwm:
            e_hwm = e_bal
        if e_hwm >= 52100.0:
            e_flck, e_flr = True, 50100.0
        elif not e_flck:
            e_flr = max(e_flr, e_hwm - 2000.0)

        if e_bal <= e_flr:
            return {"passed": False, "eval_days": t_idx + 1, "breached_eval": True, "payouts": 0, "net_cash": 0.0, "funded_days": 0}
        if e_bal >= 53000.0:
            passed, t_pass = True, t_idx + 1
            break

    if not passed:
        return {"passed": False, "eval_days": max_eval, "breached_eval": False, "payouts": 0, "net_cash": 0.0, "funded_days": 0}

    # Funded Phase (LucidPro: $52,100 buffer + 40% consistency)
    f_bal, f_hwm, f_flr, f_flck = 50000.0, 50000.0, 48000.0, False
    payouts, net_cash = 0, 0.0
    cycle_start_bal = 50000.0
    max_cycle_day = 0.0
    target = 53600.0  # $52,100 buffer + $1,500 withdrawal
    funded_days, first_pay_days = 0, None

    for d in indices[t_pass : t_pass + max_fund * max_payouts]:
        funded_days += 1
        buf = f_bal - f_flr
        tier = 90 if buf < 1050.0 else (165 if (not f_flck and f_hwm < 52100.0) else 245)

        mae = tier_data[tier]["mae"][d]
        raw_pnl = tier_data[tier]["pnl"][d]
        # Respect 40% consistency (cap daily profit at $1,380 for cycle 1, $780 for cycle 2+)
        daily_cap = 1380.0 if payouts == 0 else 780.0
        pnl = min(daily_cap, max(-600.0, raw_pnl))

        if f_bal + mae <= f_flr:
            break

        f_bal += pnl
        if pnl > max_cycle_day:
            max_cycle_day = pnl
        if f_bal > f_hwm:
            f_hwm = f_bal
        if f_hwm >= 52100.0:
            f_flck, f_flr = True, 50100.0
        elif not f_flck:
            f_flr = max(f_flr, f_hwm - 2000.0)
        if f_bal <= f_flr:
            break

        cycle_prof = f_bal - cycle_start_bal
        if f_bal >= target and cycle_prof >= 500.0 and max_cycle_day <= 0.40 * cycle_prof:
            cap_w = 2000.0 if payouts == 0 else 2500.0
            gross_w = min(cap_w, f_bal - 52100.0)
            if gross_w >= 500.0:
                payouts += 1
                net_cash += gross_w * 0.90
                if first_pay_days is None:
                    first_pay_days = funded_days
                f_bal -= gross_w
                cycle_start_bal = f_bal
                max_cycle_day = 0.0
                target = 54100.0  # $2,000 gross withdrawal on subsequent cycles
                if payouts >= max_payouts:
                    break

    return {"passed": True, "eval_days": t_pass, "breached_eval": False, "payouts": payouts, "net_cash": net_cash, "funded_days": first_pay_days or funded_days}


def run_multi_prop_mc(
    tier_data: Dict[int, Dict[str, np.ndarray]],
    num_simulations: int = 10000,
    block_size: int = 5,
    seed: int = 42
) -> Dict[str, Dict[str, Any]]:
    """Runs identical 10,000-trial stationary block bootstrap across Tradeify, LucidFlex, and LucidPro."""
    rng = np.random.default_rng(seed)
    n_days = len(tier_data[165]["pnl"])
    num_blocks = (250 + 250 * 3) // block_size + 2

    # Pre-sample identical block paths for apples-to-apples comparison across all 3 prop rules!
    all_paths = []
    for _ in range(num_simulations):
        starts = rng.integers(0, max(1, n_days - block_size), size=num_blocks)
        idx = []
        for s in starts:
            idx.extend(range(int(s), int(s) + block_size))
        all_paths.append(idx)

    configs = [
        ("Tradeify $50K Growth", simulate_tradeify_trial, 87.0),
        ("LucidFlex $50K", simulate_lucidflex_trial, 95.0),
        ("LucidPro $50K", simulate_lucidpro_trial, 126.0),
    ]

    summary = {}
    for name, fn, fee in configs:
        passed_cnt, pass_60d, pass_90d, pass_180d, breach_cnt = 0, 0, 0, 0, 0
        pay1_cnt, pay2_cnt, pay3_cnt = 0, 0, 0
        eval_days_l, fund_days_l, total_cash_l, payouts_l = [], [], [], []

        for path in all_paths:
            r = fn(path, tier_data)
            total_cash_l.append(r["net_cash"])
            payouts_l.append(r["payouts"])
            if r["passed"]:
                passed_cnt += 1
                ed = r["eval_days"]
                eval_days_l.append(ed)
                if ed <= 60: pass_60d += 1
                if ed <= 90: pass_90d += 1
                if ed <= 180: pass_180d += 1
                if r["payouts"] >= 1:
                    pay1_cnt += 1
                    fund_days_l.append(r["funded_days"])
                if r["payouts"] >= 2: pay2_cnt += 1
                if r["payouts"] >= 3: pay3_cnt += 1
            elif r["breached_eval"]:
                breach_cnt += 1

        p_pass = passed_cnt / num_simulations * 100.0
        p_pay1 = pay1_cnt / num_simulations * 100.0
        cond_pay1 = pay1_cnt / max(1, passed_cnt) * 100.0
        mean_ltv_cash = float(np.mean(total_cash_l))
        ltv_ev = mean_ltv_cash - fee
        mean_payouts = float(np.mean(payouts_l))
        # Single-payout EV (approx 1st payout only)
        first_pay_ev = (p_pay1 / 100.0) * (1350.0 if "LucidFlex" not in name else 1350.0) - fee

        summary[name] = {
            "fee": fee,
            "pass_60d_pct": pass_60d / num_simulations * 100.0,
            "pass_90d_pct": pass_90d / num_simulations * 100.0,
            "pass_250d_pct": p_pass,
            "breach_eval_pct": breach_cnt / num_simulations * 100.0,
            "median_eval_days": float(np.median(eval_days_l)) if eval_days_l else 0.0,
            "cond_payout1_pct": cond_pay1,
            "uncond_payout1_pct": p_pay1,
            "uncond_payout2_pct": pay2_cnt / num_simulations * 100.0,
            "uncond_payout3_pct": pay3_cnt / num_simulations * 100.0,
            "median_funded_days": float(np.median(fund_days_l)) if fund_days_l else 0.0,
            "mean_payouts": mean_payouts,
            "ltv_net_ev": ltv_ev,
            "ltv_roi_pct": (ltv_ev / fee) * 100.0,
        }

    return summary
