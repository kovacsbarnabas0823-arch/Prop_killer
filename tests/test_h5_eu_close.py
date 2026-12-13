"""
tests/test_h5_eu_close.py - Unit & Zero-Lookahead Causality Tests for Module H5 (11:30 ET EU Close Continuation)
"""

from datetime import date
import numpy as np
import pandas as pd
import pytz

from strategies.h5_eu_close_continuation import H5EUCloseContinuation

tz_ny = pytz.timezone("America/New_York")


def _make_synthetic_session(session_date: date, trend_pts: float = 120.0) -> pd.DataFrame:
    times = pd.date_range(
        f"{session_date} 09:30:00",
        f"{session_date} 15:44:00",
        freq="1min",
        tz=tz_ny,
    )
    n = len(times)
    # Smooth directional morning drift up to 11:29 (first 120 bars), then flat
    drift = np.linspace(0.0, trend_pts, 120)
    tail = np.full(n - 120, trend_pts)
    prices = 20000.0 + np.concatenate([drift, tail])
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices + 2.0,
            "Low": prices - 2.0,
            "Close": prices + 0.5,
            "Volume": np.full(n, 200.0),
        },
        index=times,
    )


def test_h5_strict_causality():
    """Mutating any bar after 11:30:00 open must NEVER alter H5's signal decision."""
    d = date(2026, 11, 20)
    df1 = _make_synthetic_session(d, trend_pts=140.0)
    df2 = df1.copy()
    # Violently crash price AFTER 11:30:00 (bars 121+)
    df2.iloc[121:, :] = 18000.0

    h5 = H5EUCloseContinuation()
    s1 = h5.evaluate_session(d, df1, daily_atr=200.0, prev_close=19980.0)
    s2 = h5.evaluate_session(d, df2, daily_atr=200.0, prev_close=19980.0)

    assert len(s1) == 1
    assert len(s2) == 1
    assert s1[0].direction == 1
    assert s1[0].entry_price == s2[0].entry_price
    assert s1[0].stop_loss_price == s2[0].stop_loss_price
    assert s1[0].execution_time == s2[0].execution_time


def test_h5_skips_cme_early_close_holiday():
    """Black Friday (2026-11-27) is a CME 13:00 early-close holiday and must be skipped."""
    d_holiday = date(2026, 11, 27)
    df = _make_synthetic_session(d_holiday, trend_pts=150.0)
    h5 = H5EUCloseContinuation()
    sigs = h5.evaluate_session(d_holiday, df, daily_atr=200.0, prev_close=19980.0)
    assert len(sigs) == 0


def test_h5_short_signal_and_bull_trap_guard():
    """Verifies short emission in normal regime and blocking under low-vol gap-up bull trap."""
    d = date(2026, 11, 20)
    df = _make_synthetic_session(d, trend_pts=-140.0)

    class DummyPrep:
        prev_day_high_map = {d: 19950.0}  # Open 20000 > PrevHigh 19950 (gap up above prev high)
        daily_atr_sma20_map = {d: 250.0}  # daily_atr 200 < sma20 250 (low-vol regime)

    h5 = H5EUCloseContinuation(use_bull_trap_guard=True)
    # Without bull trap (high vol): short fires
    s_norm = h5.evaluate_session(d, df, daily_atr=200.0, prev_close=20050.0, preprocessor=None)
    assert len(s_norm) == 1
    assert s_norm[0].direction == -1

    # With bull trap (low vol + open > prev high): short blocked
    s_trap = h5.evaluate_session(d, df, daily_atr=200.0, prev_close=19940.0, preprocessor=DummyPrep())
    assert len(s_trap) == 0
