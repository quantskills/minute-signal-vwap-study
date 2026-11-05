"""Backtest engine with pluggable exit rules, layered on top of the frozen engine.

`engine.py` is part of the frozen chain and must not be modified, so this module imports its
signal computation and re-implements only the trade loop, adding exit rules:

    z_only        exit when |z| <= theta_out        (must reproduce the frozen 134 trades)
    time_stop(n)  additionally exit after n bars in the trade
    fixed_stop(t) additionally exit when the adverse excursion reaches t ticks
    target(t)     additionally exit when the favourable excursion reaches t ticks

The reproduction check is the guard against silent drift: with exit_rule="z_only" on
1-minute bars and the frozen parameters, the trade ledger must match `oos_trades.csv`
bar-for-bar. If it does not, nothing else in the search is trustworthy.

Everything else is inherited from `engine.py` verbatim in spirit:
- signal at bar t fills at open(t+k), k>=1; the signal bar's own close is never used
- no new entry when the signal or fill clock exceeds 14:30
- forced flat at the last bar's close
- trend guard blocks new entries when |OLS t| > threshold
- one lot, no pyramiding, one position at a time
- state resets per trading_date
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import engine as E


def parse_exit_rule(kind: str, value: float | None = None) -> dict:
    if kind == "z_only":
        return {"kind": "z_only", "value": None}
    if kind in ("time_stop", "fixed_stop", "target"):
        if value is None:
            raise ValueError(f"{kind} needs a value")
        return {"kind": kind, "value": float(value)}
    raise ValueError(f"unknown exit rule {kind}")


def run_backtest_v2(sig: pd.DataFrame, params: E.SignalParams, cost: E.CostSpec,
                    k: int = 1, exit_rule: dict | None = None,
                    entry_filter: pd.Series | None = None) -> pd.DataFrame:
    """Simulate one lot with a pluggable exit rule.

    `entry_filter` is an optional boolean Series aligned to `sig`'s index; a True value means
    "this bar's entry is allowed". It must be computable from information available at that
    bar (no future data) — the caller is responsible for that, and the grid only ever passes
    causal features.
    """
    rule = exit_rule or {"kind": "z_only", "value": None}
    mult = cost.multiplier
    slip_pts = cost.slip_ticks * cost.tick
    cutoff = params.entry_cutoff
    records = []

    allowed = None if entry_filter is None else np.asarray(entry_filter.fillna(False), dtype=bool)

    for td, idx in sig.groupby("trading_date", sort=False).indices.items():
        g = sig.iloc[idx]
        n = len(g)
        if n < 2:
            continue
        op = g["open"].to_numpy(dtype=float)
        hi = g["high"].to_numpy(dtype=float)
        lo = g["low"].to_numpy(dtype=float)
        cl = g["close"].to_numpy(dtype=float)
        bt = g["bar_time"].to_numpy()
        el = g["entry_long"].to_numpy(dtype=bool)
        es = g["entry_short"].to_numpy(dtype=bool)
        tb = g["trend_block"].to_numpy(dtype=bool)
        xs = g["exit_sig"].to_numpy(dtype=bool)
        z = g["z"].to_numpy(dtype=float)
        dts = g["datetime"].to_numpy()
        if allowed is not None:
            # map the global filter to this day's positions
            el = el & allowed[idx]
            es = es & allowed[idx]

        cand = (el | es) & (~tb)
        last = n - 1
        i = 0
        while i <= last:
            nxt = np.flatnonzero(cand[i:])
            if nxt.size == 0:
                break
            i = int(i + nxt[0])
            if bt[i] >= cutoff:
                i += 1
                continue
            if i >= last:
                i += 1
                continue
            f = i + k
            if f > last or bt[f] > cutoff:
                i += 1
                continue
            d = 1.0 if el[i] else -1.0
            entry_raw = op[f]
            entry_px = entry_raw + d * slip_pts

            exit_idx = None
            g_fill = None
            # --- rule-specific early exits, evaluated on bars after entry -------------
            stop_px = None
            tgt_px = None
            if rule["kind"] == "fixed_stop":
                stop_px = entry_raw - d * rule["value"] * cost.tick
            elif rule["kind"] == "target":
                tgt_px = entry_raw + d * rule["value"] * cost.tick
            t_deadline = f + int(rule["value"]) if rule["kind"] == "time_stop" else None

            for j in range(f, n):
                # check intrabar barriers on bar j (high/low), then the z exit at its close
                if stop_px is not None:
                    hit = (lo[j] <= stop_px) if d > 0 else (hi[j] >= stop_px)
                    if hit:
                        exit_idx, g_fill = j, j
                        break
                if tgt_px is not None:
                    hit = (hi[j] >= tgt_px) if d > 0 else (lo[j] <= tgt_px)
                    if hit:
                        exit_idx, g_fill = j, j
                        break
                if t_deadline is not None and j >= t_deadline:
                    exit_idx, g_fill = j, j
                    break
                if xs[j]:
                    gj = j + k if k > 0 else j
                    if gj <= last and gj > f:
                        exit_idx, g_fill = j, gj
                        break

            forced = exit_idx is None
            if forced:
                g_fill = last
                exit_raw = cl[last]
            else:
                if rule["kind"] in ("fixed_stop", "target", "time_stop") and g_fill == exit_idx:
                    # barrier / time exits fill at that bar's close (documented choice: a
                    # tick-level touch price is not available from minute bars)
                    exit_raw = cl[exit_idx]
                    g_fill = exit_idx
                else:
                    exit_raw = op[g_fill] if k > 0 else cl[g_fill]
            exit_px = exit_raw - d * slip_pts
            gross = d * (exit_raw - entry_raw) * mult
            slip_cost = 2.0 * slip_pts * mult
            fee_cost = cost.fee_open * entry_raw * mult + cost.fee_close * exit_raw * mult
            net = gross - slip_cost - fee_cost
            records.append({
                "trading_date": td, "dir": int(d),
                "entry_dt": dts[f] if k > 0 else dts[i],
                "entry_bar_time": bt[f] if k > 0 else bt[i],
                "signal_bar_time": bt[i],
                "exit_dt": dts[g_fill], "exit_bar_time": bt[g_fill],
                "entry_signal_idx_offset": int(f - i),
                "entry_raw": float(entry_raw), "entry_px": float(entry_px),
                "exit_raw": float(exit_raw), "exit_px": float(exit_px),
                "forced_close": bool(forced),
                "hold_bars": int(g_fill - f),
                "entry_z": float(z[i]),
                "gross_pnl": float(gross), "slip_cost": float(slip_cost),
                "fee_cost": float(fee_cost), "net_pnl": float(net),
                "notional_entry": float(entry_raw * mult),
            })
            i = max(g_fill, i + 1)

    cols = ["trading_date", "dir", "entry_dt", "entry_bar_time", "signal_bar_time", "exit_dt",
            "exit_bar_time", "entry_signal_idx_offset", "entry_raw", "entry_px", "exit_raw",
            "exit_px", "forced_close", "hold_bars", "entry_z", "gross_pnl", "slip_cost",
            "fee_cost", "net_pnl", "notional_entry"]
    return pd.DataFrame(records, columns=cols)


def reproduce_frozen(im_bars: pd.DataFrame, params: E.SignalParams, cost: E.CostSpec,
                     start: str, end: str) -> tuple[bool, dict]:
    """Re-run the frozen contract and compare with oos_trades.csv."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ref = pd.read_csv(os.path.join(root, "oos_trades.csv"))
    ref["trading_date"] = ref["trading_date"].astype(str)

    sig = E.compute_signal(im_bars, cost.multiplier, params)
    win = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    got = run_backtest_v2(win, params, cost, k=1, exit_rule=parse_exit_rule("z_only"))

    ok = True
    detail = {"n_ref": len(ref), "n_got": len(got)}
    if len(ref) != len(got):
        ok = False
        detail["problem"] = "trade count differs"
    else:
        keys = ["trading_date", "entry_bar_time", "exit_bar_time", "entry_raw", "exit_raw"]
        for key in keys:
            a = ref[key].astype(str).to_numpy()
            b = got[key].astype(str).to_numpy()
            if not np.array_equal(a, b):
                ok = False
                detail.setdefault("mismatch", []).append(key)
        if abs(float(ref["net_pnl"].sum()) - float(got["net_pnl"].sum())) > 1e-6:
            ok = False
            detail["net_ref"] = float(ref["net_pnl"].sum())
            detail["net_got"] = float(got["net_pnl"].sum())
    detail["ok"] = ok
    return ok, detail
