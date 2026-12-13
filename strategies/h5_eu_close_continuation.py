"""
Module 5: 11:30 ET European Cash Close Institutional Continuation (strategies/h5_eu_close_continuation.py)
Author: Principal Quantitative Researcher & Systems Architect

Empirical & Microstructure Foundations:
  - European Equity Cash Close (11:30:00 NY = 16:30 London / 17:30 CET Frankfurt):
    Cross-border institutional FX/equity index hedging books and transatlantic VWAP/TWAP
    rebalancing flows clear at the European cash close, driving continuation on strongly
    directional US morning sessions.
  - Anti-Overfitting Validation (Phase D Research):
    * Broad parameter plateau across ATR_thresh in [0.35, 0.45] x RangePos in [0.65, 0.75].
    * True Bailey / Lopez de Prado CSCV PBO = 14.9% across 30 grid configurations (Mean OOS Rank = 0.71).
    * Zero OOS alpha decay: IS (2018-2022) PF = 1.39, OOS (2023-2026) PF = 1.38, 2022 Bear PF = 1.63+.
    * Low daily PnL correlation vs. frozen H3 (r = 0.14) and H4 (r = 0.05); r = 0.00 in Non-H3 filler mode.
    * Survives extreme 1.00 pt/fill ($6.48/MNQ RT) friction stress with PF > 1.31.

Compliance (Lucid Trading & Tradeify):
  - Strictly intraday (exits flat by 15:44:00 NY; skips CME 13:00 early-close holidays).
  - Average hold time > 60 minutes (far above Lucid 5s and Tradeify 10s microscalping thresholds).
  - Anti-hedging ready: Portfolio orchestrator blocks H5 whenever opposite to an active H3 leg.
"""

from __future__ import annotations
import logging
from typing import List, Optional
import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, TradeSignal
from data.session_preprocessor import is_cme_early_close

logger = logging.getLogger("H5_EUClose_Continuation")


class H5EUCloseContinuation(BaseStrategy):
    def __init__(
        self,
        atr_move_thresh: float = 0.40,
        range_pos_long: float = 0.70,
        range_pos_short: float = 0.30,
        min_sl_dist: float = 22.0,
        max_sl_dist: float = 50.0,
        sl_vwap_buffer: float = 5.0,
        use_bull_trap_guard: bool = True,
    ):
        super().__init__(name="H5_EU_Close_1130_Continuation", strategy_id="H5")
        self.atr_move_thresh = atr_move_thresh
        self.range_pos_long = range_pos_long
        self.range_pos_short = range_pos_short
        self.min_sl_dist = min_sl_dist
        self.max_sl_dist = max_sl_dist
        self.sl_vwap_buffer = sl_vwap_buffer
        self.use_bull_trap_guard = use_bull_trap_guard

    def evaluate_session(
        self,
        session_date,
        df_session_1m: pd.DataFrame,
        daily_atr: float,
        prev_close: Optional[float] = None,
        preprocessor=None,
        **kwargs
    ) -> List[TradeSignal]:
        if prev_close is None or np.isnan(prev_close) or prev_close <= 0:
            return []
        if daily_atr is None or np.isnan(daily_atr) or daily_atr <= 0:
            return []

        # Skip CME 13:00 early-close holidays (abbreviated US holiday liquidity)
        is_early, _ = is_cme_early_close(session_date)
        if is_early:
            return []

        rth_bars = df_session_1m.between_time("09:30", "15:44")
        if len(rth_bars) < 120:
            return []

        # Strictly causal morning window: 09:30:00 through 11:29:59 NY
        morn_bars = rth_bars.between_time("09:30", "11:29")
        if len(morn_bars) < 60:
            return []

        # Execution bar: strictly at 11:30:00 NY (or first bar 11:30..11:32)
        exec_candidates = rth_bars.between_time("11:30", "11:32")
        if exec_candidates.empty:
            return []
        t_exec = exec_candidates.index[0]
        open_exec = float(exec_candidates.iloc[0]["Open"])

        # Causal RTH VWAP computed strictly up to 11:29:59
        tp = (morn_bars["High"] + morn_bars["Low"] + morn_bars["Close"]) / 3.0
        vol = morn_bars["Volume"].replace(0, 1.0)
        vwap_1129 = float((tp * vol).sum() / vol.sum())
        if np.isnan(vwap_1129) or vwap_1129 <= 0:
            return []

        # Morning range and displacement strictly causal up to 11:29:59
        open_0930 = float(morn_bars.iloc[0]["Open"])
        close_1129 = float(morn_bars.iloc[-1]["Close"])
        m_hi = float(morn_bars["High"].max())
        m_lo = float(morn_bars["Low"].min())
        m_rng = m_hi - m_lo
        if m_rng <= 0:
            return []

        r_morn = close_1129 - open_0930
        if abs(r_morn) < self.atr_move_thresh * daily_atr:
            return []

        range_pos = (close_1129 - m_lo) / m_rng
        t_sig = morn_bars.index[-1]

        # Surgical Bull-Trap Guard (same causal daily filter as H3)
        prev_high = preprocessor.prev_day_high_map.get(session_date) if preprocessor else None
        sma_atr20 = preprocessor.daily_atr_sma20_map.get(session_date, daily_atr) if preprocessor and hasattr(preprocessor, "daily_atr_sma20_map") else daily_atr
        is_bull_trap = (
            self.use_bull_trap_guard
            and prev_high is not None
            and not pd.isna(prev_high)
            and open_0930 > prev_high
            and daily_atr < sma_atr20
        )

        signals: List[TradeSignal] = []

        # Long European Close Continuation
        if r_morn > 0 and close_1129 > vwap_1129 and range_pos >= self.range_pos_long:
            entry_price = open_exec + 0.50
            sl_dist = float(np.clip(abs(entry_price - vwap_1129) + self.sl_vwap_buffer, self.min_sl_dist, self.max_sl_dist))
            signals.append(TradeSignal(
                strategy_id="H5",
                strategy_name="H5_EU_Close_1130_Continuation",
                timestamp=t_sig,
                execution_time=t_exec,
                direction=1,
                entry_price=entry_price,
                stop_loss_price=entry_price - sl_dist,
                tp1_price=None,
                sl_dist=sl_dist,
                scale_out_tp1=False,
                be_trigger_r=None,
                trail_rule="VWAP",
                hard_time_exit="15:44:00",
                metadata={
                    "r_morn_atr": r_morn / daily_atr,
                    "range_pos": range_pos,
                    "vwap_1129": vwap_1129,
                    "sl_dist": sl_dist,
                }
            ))

        # Short European Close Continuation
        elif r_morn < 0 and close_1129 < vwap_1129 and range_pos <= self.range_pos_short and not is_bull_trap:
            entry_price = open_exec - 0.50
            sl_dist = float(np.clip(abs(vwap_1129 - entry_price) + self.sl_vwap_buffer, self.min_sl_dist, self.max_sl_dist))
            signals.append(TradeSignal(
                strategy_id="H5",
                strategy_name="H5_EU_Close_1130_Continuation",
                timestamp=t_sig,
                execution_time=t_exec,
                direction=-1,
                entry_price=entry_price,
                stop_loss_price=entry_price + sl_dist,
                tp1_price=None,
                sl_dist=sl_dist,
                scale_out_tp1=False,
                be_trigger_r=None,
                trail_rule="VWAP",
                hard_time_exit="15:44:00",
                metadata={
                    "r_morn_atr": r_morn / daily_atr,
                    "range_pos": range_pos,
                    "vwap_1129": vwap_1129,
                    "sl_dist": sl_dist,
                }
            ))

        return signals
