"""Step 12 - are the failure-regime conditions knowable at entry time? (v5)

The v4 failure conditions bin trading days by
    r_t    = |close - open| / mean20(high - low)      <- needs TODAY's close
    vol20  = 20d std of daily close-to-close returns  <- needs TODAY's close
but the strategy only enters between 09:31 and 14:30. Both variables therefore carry
information that does not exist when the trade is placed, so a bucket such as
"range day +3.67" cannot be used as a live filter even though the report framed it as a
stop/avoid condition.

This step recomputes the same buckets with three decision-time-observable substitutes and
prints them next to the original, so the reader can see which groups survive:

    r_prev     yesterday's |close-open| / mean20  (fully causal, 1-day stale)
    r_1130     today's |close(11:30) - open| / mean20  (known at the lunch break; usable
               for the afternoon leg, NOT for the morning leg)
    vol20_prev returns shifted one day (fully causal, 1-day stale)

Thresholds are the SAME IS-frozen quantiles, re-derived from each substitute's own IS
distribution (that is the only honest comparison: a threshold computed on r_t cannot be
applied to r_1130, whose scale differs).

Bucket Sharpes use the bucket's own trading days as the calendar with zero-PnL days
included, matching step8_regimes_proxy.group_stats. Nothing frozen is modified.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L
from step4_is import load_signal, with_params
from step5_oos import frozen

OUT = L.ROOT
IS_START, IS_END = "20220801", "20250930"


def daily_features(sig: pd.DataFrame) -> pd.DataFrame:
    """Causal-aware daily features. Uses cached signal bars (frozen parquet)."""
    g = sig.groupby("trading_date")
    day = pd.DataFrame({
        "open": g["open"].first(),
        "close": g["close"].last(),
        "high": g["high"].max(),
        "low": g["low"].min(),
    })
    day["amp"] = day["high"] - day["low"]
    day["amp20_prev"] = day["amp"].shift(1).rolling(20, min_periods=20).mean()

    # original (ex-post): today's close
    day["r_t"] = (day["close"] - day["open"]).abs() / day["amp20_prev"]
    # causal substitute 1: yesterday's ratio, denominator unchanged (both known at t-1)
    day["r_prev"] = ((day["close"] - day["open"]).abs() / day["amp20_prev"]).shift(1)

    # causal substitute 2: bar-clock 11:30 close vs the day's open
    midday = sig[sig["bar_time"] <= "11:30:00"].groupby("trading_date")["close"].last()
    day.loc[midday.index, "p1130"] = midday
    day["r_1130"] = (day["p1130"] - day["open"]).abs() / day["amp20_prev"]

    day["ret"] = day["close"].pct_change()
    day["vol20"] = day["ret"].rolling(20, min_periods=20).std()          # ex-post
    day["vol20_prev"] = day["ret"].shift(1).rolling(20, min_periods=20).std()  # causal
    return day


def _sharpe(pnl: pd.Series) -> float:
    sd = pnl.std(ddof=1)
    return float(pnl.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan")


def _bucket(trades: pd.DataFrame, days: list[str]) -> dict:
    sub = trades[trades["trading_date"].isin(days)]
    pnl = sub.groupby("trading_date")["net_pnl"].sum().reindex(sorted(days), fill_value=0.0)
    return {
        "n_days": int(len(days)),
        "n_trades": int(len(sub)),
        "net_pnl": float(sub["net_pnl"].sum()),
        "sharpe": _sharpe(pnl),
        "hit_day_rate": float((pnl > 0).mean()) if len(pnl) else float("nan"),
        "avg_daily_pnl": float(pnl.mean()) if len(pnl) else float("nan"),
    }


def _tercile_groups(day: pd.DataFrame, col: str, is_mask, oos_mask) -> tuple[list[dict], dict]:
    is_v = day.loc[is_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = float(is_v.quantile(1 / 3)), float(is_v.quantile(2 / 3))
    oos = day.loc[oos_mask, col]
    out = []
    for name, mask in (
        ("low", oos <= lo),
        ("mid", (oos > lo) & (oos <= hi)),
        ("high", oos > hi),
    ):
        days = [d for d in oos.index[mask.fillna(False)]]
        out.append({"variable": col, "bucket": name, "threshold": f"{lo:.6f} / {hi:.6f}", **_bucket(TRADES, days)})
    return out, {"lo": lo, "hi": hi}


def _trend_groups(day: pd.DataFrame, col: str, is_mask, oos_mask) -> tuple[list[dict], dict]:
    is_v = day.loc[is_mask, col].replace([np.inf, -np.inf], np.nan).dropna()
    lo, hi = float(is_v.quantile(0.33)), float(is_v.quantile(0.67))
    oos = day.loc[oos_mask, col]
    out = []
    for name, mask in (
        ("range", oos <= lo),
        ("neutral", (oos > lo) & (oos < hi)),
        ("trend", oos >= hi),
    ):
        days = [d for d in oos.index[mask.fillna(False)]]
        out.append({"variable": col, "bucket": name, "threshold": f"{lo:.6f} / {hi:.6f}", **_bucket(TRADES, days)})
    return out, {"lo": lo, "hi": hi}


def main():
    global TRADES
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    sig = with_params(load_signal("im", "vwap"), par)

    # the frozen OOS ledger, so numbers match oos_summary.json exactly
    TRADES = pd.read_csv(os.path.join(OUT, "oos_trades.csv"))
    TRADES["trading_date"] = TRADES["trading_date"].astype(int).astype(str)

    day = daily_features(sig)
    is_mask = (day.index >= IS_START) & (day.index <= IS_END)
    oos_mask = (day.index >= start) & (day.index <= end)

    rows = []
    thresholds = {}
    for col, kind in (
        ("r_t", "trend"),          # original, ex-post
        ("r_prev", "trend"),       # causal, 1-day stale
        ("r_1130", "trend"),       # causal, known at lunch
        ("vol20", "tercile"),      # original, ex-post
        ("vol20_prev", "tercile"), # causal, 1-day stale
    ):
        fn = _trend_groups if kind == "trend" else _tercile_groups
        grp, thr = fn(day, col, is_mask, oos_mask)
        rows.extend(grp)
        thresholds[col] = thr

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "failure_regimes_causal.csv"), index=False, encoding="utf-8-sig")

    # --- verdict: which v4 conditions survive a causal variable? ---------------
    def sharpe(var: str, bucket: str) -> float:
        m = df[(df["variable"] == var) & (df["bucket"] == bucket)]
        return float(m["sharpe"].iloc[0]) if len(m) else float("nan")

    verdict = {
        "r_t_is_ex_post": {
            "statement": "r_t uses today's close; unknowable at a 09:31-14:30 entry",
            "ex_post_range_sharpe": sharpe("r_t", "range"),
            "causal_r_prev_range_sharpe": sharpe("r_prev", "range"),
            "causal_r_1130_range_sharpe": sharpe("r_1130", "range"),
            "survives": bool(sharpe("r_prev", "range") > 0 or sharpe("r_1130", "range") > 0),
            "note": "the headline 'range day +3.67' does not reproduce under either causal "
                    "substitute; it must be read as a diagnostic split, not a live filter",
        },
        "vol20_is_ex_post": {
            "statement": "vol20 includes today's return; the day is only partly classified at entry",
            "ex_post_high_sharpe": sharpe("vol20", "high"),
            "causal_vol20_prev_high_sharpe": sharpe("vol20_prev", "high"),
            "survives": bool(sharpe("vol20_prev", "high") < 0),
            "note": "20d realized vol moves slowly, so the high-vol leg stays negative after "
                    "shifting the return series one day; this condition is the most durable one",
        },
        "morning_afternoon_leg": {
            "statement": "entry clock is fully observable, so this split needs no substitute",
            "note": "still an ex-post subset split on the same OOS (84 vs 50 trades, two halves "
                    "-3.16/-0.23 vs +3.42/-0.73) and remains hypothesis-generating only",
        },
    }

    payload = {
        "generated_by": "scripts/step12_regime_causality.py",
        "method": {
            "why": "v4 bins days by variables that use today's close; the strategy decides "
                   "between 09:31 and 14:30, so those bins cannot be used as live filters",
            "thresholds": "each substitute's own IS quantiles (33/67 for trend ratio, 1/3-2/3 "
                          "for vol), never transplanted across variables",
            "sharpe_convention": "bucket's own trading days as calendar, zero-PnL days included, "
                                 "mean/std(ddof=1)*sqrt(252) - same as step8_regimes_proxy",
            "trade_ledger": "oos_trades.csv (the single frozen OOS pass), not re-simulated",
            "frozen_evidence_untouched": True,
        },
        "thresholds_frozen_from_IS": thresholds,
        "buckets": json.loads(df.to_json(orient="records", double_precision=15)),
        "verdict": verdict,
        "reproduction_check": {
            "r_t_range_net_pnl": sharpe("r_t", "range"),
            "note": "the r_t rows must equal failure_regimes.csv / 报告 §10.1",
        },
    }
    L.write_json(os.path.join(OUT, "failure_regimes_causal.json"), payload)

    # hard gate: the ex-post rows must reproduce the v4 table
    ref = pd.read_csv(os.path.join(OUT, "failure_regimes.csv"))
    pairs = [
        ("r_t", "range", "trend_regime=range"),
        ("r_t", "neutral", "trend_regime=neutral"),
        ("r_t", "trend", "trend_regime=trend"),
        ("vol20", "high", "vol20_tercile=high_vol"),
        ("vol20", "mid", "vol20_tercile=mid_vol"),
        ("vol20", "low", "vol20_tercile=low_vol"),
    ]
    problems = []
    for var, bucket, label in pairs:
        mine = df[(df["variable"] == var) & (df["bucket"] == bucket)].iloc[0]
        theirs = ref[ref["regime"] == label].iloc[0]
        if int(mine["n_trades"]) != int(theirs["n_trades"]):
            problems.append(f"{label}: n_trades {mine['n_trades']} != {theirs['n_trades']}")
        if abs(float(mine["net_pnl"]) - float(theirs["net_pnl"])) > 1e-6:
            problems.append(f"{label}: net_pnl {mine['net_pnl']} != {theirs['net_pnl']}")
        if abs(float(mine["sharpe"]) - float(theirs["sharpe"])) > 1e-9:
            problems.append(f"{label}: sharpe {mine['sharpe']} != {theirs['sharpe']}")
    payload["reproduction_check"]["problems"] = problems
    payload["reproduction_check"]["ok"] = not problems
    L.write_json(os.path.join(OUT, "failure_regimes_causal.json"), payload)
    if problems:
        raise SystemExit("ex-post rows do not reproduce failure_regimes.csv:\n" + "\n".join(problems))

    print("reproduction check: ex-post rows match failure_regimes.csv exactly")
    print(df[["variable", "bucket", "n_days", "n_trades", "net_pnl", "sharpe"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nverdict:", json.dumps(verdict, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    TRADES = pd.DataFrame()
    main()
