"""Resample 1-minute dominant bars into 5m / 15m bars without crossing sessions.

Why: cost per trade is fixed (~473 CNY at the frozen rate) while gross profit scales with
the size of the move captured. Coarser bars therefore raise gross per trade at unchanged
cost. The referenced skill's own optimized runner also defaults to 5-minute bars
(PARAM_BAR_MINUTES=5), so this step improves contract fidelity as well.

Session safety: CFFEX day sessions are 09:31-11:30 and 13:01-15:00 (bar-start stamps).
An aggregation must never bridge 11:30 -> 13:01 or 15:00 -> next 09:31, otherwise a 15m
bar would contain a 90-minute gap. Bars are grouped by (trading_date, session, offset).

Volume conservation is asserted: the sum of resampled volume equals the 1-minute sum
per trading_date. A failed assertion aborts rather than silently producing a bar that
lost volume.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

DATA_ROOT = os.path.join("E" + os.sep, "期货数据")
INSTRUMENTS = {
    # instrument -> (multiplier, tick)
    "IM": (200.0, 0.2),
    "IC": (200.0, 0.2),
    "IH": (300.0, 0.2),
    "IF": (300.0, 0.2),
}

# bar-start clock bounds for each session segment, inclusive
SESSIONS = [("09:31:00", "11:30:00"), ("13:01:00", "15:00:00")]


def load_dominant(inst: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = os.path.join(DATA_ROOT, inst, "1min_dominant.parquet")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    cols = columns or ["trading_date", "datetime", "open", "high", "low", "close",
                       "volume", "amount", "open_interest"]
    df = pd.read_parquet(path, columns=cols)
    df["trading_date"] = df["trading_date"].astype(str)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["trading_date", "datetime"]).reset_index(drop=True)
    df["bar_time"] = df["datetime"].dt.strftime("%H:%M:%S")
    return df


def _session_of(t: str) -> str | None:
    for i, (a, b) in enumerate(SESSIONS):
        if a <= t <= b:
            return f"s{i}"
    return None


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate 1m bars into `minutes`-minute bars inside each session segment.

    The offset within a session is `floor(bar_index / minutes)`, which keeps every output
    bar inside one session and never pads a short tail with the next session's data.
    """
    if minutes not in (5, 15, 30):
        raise ValueError("minutes must be 5, 15 or 30")

    out = df.copy()
    out["session"] = out["bar_time"].map(_session_of)
    if out["session"].isna().any():
        bad = out.loc[out["session"].isna(), "bar_time"].unique()[:5]
        raise SystemExit(f"bars outside the declared sessions: {list(bad)}")

    out["_idx"] = out.groupby(["trading_date", "session"], sort=False).cumcount()
    out["_grp"] = out["_idx"] // minutes

    g = out.groupby(["trading_date", "session", "_grp"], sort=False)
    agg = g.agg(
        datetime=("datetime", "first"),
        bar_time=("bar_time", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        amount=("amount", "sum"),
        n_bars=("open", "size"),
    ).reset_index()

    agg["bar_time"] = agg["datetime"].dt.strftime("%H:%M:%S")
    # a bar is complete if it holds `minutes` one-minute bars; short tails are dropped so a
    # partially-filled bar cannot be mistaken for a full one
    agg = agg[agg["n_bars"] == minutes].drop(columns=["n_bars", "_grp", "session"])
    return agg.sort_values(["trading_date", "datetime"]).reset_index(drop=True)


def check_conservation(df1: pd.DataFrame, dfn: pd.DataFrame, minutes: int) -> None:
    """Assert that resampling lost no volume and no trading day."""
    a = df1.groupby("trading_date")["volume"].sum()
    b = dfn.groupby("trading_date")["volume"].sum()
    common = a.index.intersection(b.index)
    diff = (a.loc[common] - b.loc[common]).abs()
    if len(diff) and diff.max() > 1e-6:
        worst = diff.idxmax()
        raise SystemExit(f"{minutes}m volume mismatch on {worst}: 1m={a[worst]} vs {minutes}m={b[worst]}")
    dropped_days = set(a.index) - set(b.index)
    if dropped_days:
        raise SystemExit(f"{minutes}m lost {len(dropped_days)} trading days entirely")


def build_all(minutes: int, instruments: tuple[str, ...] = tuple(INSTRUMENTS)) -> dict:
    frames = {}
    for inst in instruments:
        raw = load_dominant(inst)
        agg = resample(raw, minutes)
        check_conservation(raw, agg, minutes)
        frames[inst] = agg
    return frames


def summarise(frames: dict, minutes: int) -> pd.DataFrame:
    rows = []
    for inst, df in frames.items():
        mult, tick = INSTRUMENTS[inst]
        price = float(df["close"].mean())
        cost_bp = (2 * tick / price + 0.000023 + 0.000230) * 1e4
        rows.append({
            "instrument": inst, "bar_minutes": minutes,
            "bars": len(df), "days": df["trading_date"].nunique(),
            "bars_per_day": round(len(df) / max(df["trading_date"].nunique(), 1), 2),
            "mean_price": round(price, 1), "multiplier": mult, "tick": tick,
            "cost_bp": round(cost_bp, 3),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for m in (5, 15):
        fr = build_all(m)
        print(f"\n=== {m}-minute bars ===")
        print(summarise(fr, m).to_string(index=False))
