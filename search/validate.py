"""L2/L3/L4 validation of the L1 survivors.

Pre-registered selection rule (fixed before any OOS number is read):
    candidates = top 5 by `edge_minus_cost_bp` among trials with `n_trades >= 20`
Rationale for the floor: an IS record of fewer than 20 trades over 771 days is under
5 trades per year and cannot be a strategy; it is a curiosity. The floor is stated here,
in the protocol, before the OOS window is opened.

Validation ladder
-----------------
L2  IM OOS 2025-10-23 .. 2026-09-30 (the frozen study's OOS; used ONCE per candidate)
    PASS: net Sharpe > 0 at BOTH fee rungs (万2.3 and 万分之3.45)
L3  cross-instrument: IC, IH, IF over the same calendar window, parameters frozen,
    no re-tuning. Different underlying indices, so this is not the same price series.
    PASS: net Sharpe > 0 on at least 2 of the 3
L4  IM forward 2026-10-08 .. 2026-10-29 (never touched by any earlier step)
    PASS: net Sharpe > 0. Sample is 16 days; a pass is directional evidence only.

A candidate is "executable" only if it clears all three. Anything that clears L2 but fails
L3 or L4 is logged as a search artefact.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)

import engine as E                      # noqa: E402
import engine_v2 as V2                  # noqa: E402
import resample as R                    # noqa: E402
from run_grid import make_params        # noqa: E402

OUT = HERE
OOS_START, OOS_END = "20251023", "20260930"
FEE_OPEN = 0.000023
FEE_RUNGS = {"wan2_3": 0.00023, "wan3_45": 0.000345}
SLIP_TICKS = 1.0
MIN_TRADES = 20
TOP_N = 5
CROSS = ("IC", "IH", "IF")
FORWARD = os.path.join(ROOT, "..", "IM-ORB-开盘区间突破", "forward", "forward_bars_im.parquet")


def load_instrument(inst: str, tf: int) -> pd.DataFrame:
    if inst == "IM" and tf == 1:
        # frozen bars are the reference for the IM 1-minute case
        df = pd.read_parquet(os.path.join(ROOT, "frozen_bars_im.parquet"),
                             columns=["trading_date", "datetime", "open", "high", "low",
                                      "close", "volume", "amount"])
        df["trading_date"] = df["trading_date"].astype(str)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values(["trading_date", "datetime"]).reset_index(drop=True)
        df["bar_time"] = df["datetime"].dt.strftime("%H:%M:%S")
        return df
    raw = R.load_dominant(inst)
    return raw if tf == 1 else R.resample(raw, tf)


def load_forward(tf: int) -> pd.DataFrame:
    df = pd.read_parquet(FORWARD)
    df["trading_date"] = df["trading_date"].astype(str)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["trading_date", "datetime"]).reset_index(drop=True)
    df["bar_time"] = df["datetime"].dt.strftime("%H:%M:%S")
    if tf > 1:
        df = R.resample(df, tf)
    return df


def run_window(bars: pd.DataFrame, par: E.SignalParams, rule: dict, fee_close: float,
               start: str, end: str, multiplier: float) -> dict:
    win = bars[(bars["trading_date"] >= start) & (bars["trading_date"] <= end)]
    if not len(win):
        return {"n_trades": 0, "net_sharpe": float("nan"), "net_pnl": float("nan")}
    calendar = sorted(win["trading_date"].unique())
    sig = E.compute_signal(win, multiplier, par)
    cost = E.CostSpec(multiplier, 0.2, SLIP_TICKS, FEE_OPEN, fee_close)
    tr = V2.run_backtest_v2(sig, par, cost, k=1, exit_rule=rule)
    if not len(tr):
        return {"n_trades": 0, "net_sharpe": float("nan"), "net_pnl": 0.0}
    m = E.summarize(tr, calendar)
    return {"n_trades": int(m["n_trades"]), "net_sharpe": m["sharpe"],
            "net_pnl": m["net_pnl"], "win_rate": m["win_rate"]}


def main() -> int:
    log = pd.read_csv(os.path.join(OUT, "search_log.csv"))
    eligible = log[log["n_trades"] >= MIN_TRADES].sort_values("edge_minus_cost_bp", ascending=False)
    cands = eligible.head(TOP_N).copy()
    print(f"selection rule: top {TOP_N} by edge among n_trades >= {MIN_TRADES}")
    print(f"eligible pool: {len(eligible)} trials; selected {len(cands)}\n")

    results = []
    for _, c in cands.iterrows():
        tf = int(c["tf_min"])
        par = make_params(float(c["theta_in"]), float(c["theta_out"]), bool(c["guard"]), tf)
        rule = V2.parse_exit_rule(c["exit_kind"],
                                  None if pd.isna(c["exit_value"]) else float(c["exit_value"]))
        cand_id = int(c["trial_id"])
        rec = {
            "trial_id": cand_id, "tf_min": tf, "theta_in": float(c["theta_in"]),
            "theta_out": float(c["theta_out"]), "guard": bool(c["guard"]),
            "exit_kind": c["exit_kind"],
            "exit_value": None if pd.isna(c["exit_value"]) else float(c["exit_value"]),
            "is_n_trades": int(c["n_trades"]), "is_net_sharpe": float(c["net_sharpe"]),
            "is_gross_bp": float(c["gross_bp"]), "is_edge_minus_cost_bp": float(c["edge_minus_cost_bp"]),
        }
        # ---- L2: IM OOS, both fee rungs -------------------------------------
        im_bars = load_instrument("IM", tf)
        l2 = {tag: run_window(im_bars, par, rule, fee, OOS_START, OOS_END, 200.0)
              for tag, fee in FEE_RUNGS.items()}
        rec["L2"] = l2
        rec["L2_pass"] = all(v["net_sharpe"] > 0 for v in l2.values() if v["n_trades"] > 0) \
            and any(v["n_trades"] > 0 for v in l2.values())

        # ---- L3: cross-instrument, same window, frozen params ----------------
        l3 = {}
        for inst in CROSS:
            mult, _ = R.INSTRUMENTS[inst]
            try:
                bars = load_instrument(inst, tf)
                l3[inst] = run_window(bars, par, rule, FEE_RUNGS["wan2_3"], OOS_START, OOS_END, mult)
            except Exception as exc:
                l3[inst] = {"error": f"{type(exc).__name__}: {exc}"}
        rec["L3"] = l3
        n_pos = sum(1 for v in l3.values() if v.get("net_sharpe", -1) > 0)
        rec["L3_pass"] = n_pos >= 2

        # ---- L4: forward (never touched) -------------------------------------
        try:
            fwd = load_forward(tf)
            days = sorted(fwd["trading_date"].unique())
            rec["L4"] = run_window(fwd, par, rule, FEE_RUNGS["wan2_3"], days[0], days[-1], 200.0)
            rec["L4_days"] = len(days)
        except Exception as exc:
            rec["L4"] = {"error": f"{type(exc).__name__}: {exc}"}
        rec["L4_pass"] = rec["L4"].get("net_sharpe", -1) > 0

        rec["verdict"] = ("executable" if (rec["L2_pass"] and rec["L3_pass"] and rec["L4_pass"])
                          else "search_artefact")
        results.append(rec)
        print(f"trial {cand_id:3d} tf={tf:2d}m th={rec['theta_in']}/{rec['theta_out']} "
              f"{c['exit_kind']:10s} | L2 {rec['L2_pass']} "
              f"({l2['wan2_3'].get('net_sharpe', float('nan')):+.3f}/{l2['wan3_45'].get('net_sharpe', float('nan')):+.3f}) "
              f"| L3 {rec['L3_pass']} ({n_pos}/3) | L4 {rec['L4_pass']} "
              f"({rec['L4'].get('net_sharpe', float('nan')):+.3f}) -> {rec['verdict']}", flush=True)

    payload = {
        "generated_by": "search/validate.py",
        "selection_rule": {"metric": "edge_minus_cost_bp", "min_trades": MIN_TRADES, "top_n": TOP_N,
                           "frozen_before_oos": True},
        "ladder": {
            "L2": "IM OOS, both fee rungs, net Sharpe > 0",
            "L3": "IC/IH/IF same window, frozen params, net Sharpe > 0 on >= 2 of 3",
            "L4": "IM forward 2026-10-08..2026-10-29, net Sharpe > 0 (16 days, directional only)",
        },
        "n_candidates": len(results),
        "n_executable": sum(1 for r in results if r["verdict"] == "executable"),
        "candidates": results,
    }
    with open(os.path.join(OUT, "validation.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"\n{payload['n_executable']}/{len(results)} candidates are executable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
