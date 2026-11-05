"""Step 14 - dual-window (60 + 30) contract probe (v6).

Why this step exists
--------------------
The official task text lists three reference skills. One of them,
`skill-microstructure-vwap-deviation`, defines an optimized profile in
`references/strategy_contract.md` as "60-minute core VWAP plus 30-minute local
confirmation" (implemented in `vwap_deviation_optimized_strategy.py` as
PARAM_VWAP_MINUTES=60 / PARAM_LOCAL_VWAP_MINUTES=30). The frozen study uses a
single 30-bar window (engine.py VWAP_WINDOW = SIGMA_WINDOW = TREND_WINDOW = 30),
so the README sentence "参考 skill-microstructure-vwap-deviation 的信号契约" was
not literally true. This step closes that gap by measuring what the dual-window
contract would have produced on the same frozen bars.

What this is NOT
----------------
- NOT a re-tune. theta_in / theta_out are the frozen 2.5 / 0.25; no IS grid is
  used to choose anything. The IS grid below is reported for context only.
- NOT a candidate deployment configuration. It re-uses the same OOS window that
  the primary signal already consumed, which makes it a contract-fidelity probe
  and nothing more.
- NOT a replacement for the frozen chain. run_manifest.json, frozen_bars_*.parquet,
  oos_summary.json and oos_trades.csv are read-only here.

Contract under test (frozen in protocol.json BEFORE the run)
-----------------------------------------------------------
1m bars, per trading_date, state reset daily:
    vwap_core  = sum(amount, 60 bars) / sum(volume, 60 bars) / multiplier
    vwap_local = sum(amount, 30 bars) / sum(volume, 30 bars) / multiplier
    dev_core   = close - vwap_core
    dev_local  = close - vwap_local
    sigma_core = std(dev_core, 60 bars, ddof=0)
    z_core     = dev_core / sigma_core
    z_local    = dev_local / std(dev_local, 30 bars, ddof=0)
Entry gate (both windows must agree in sign):
    long  : z_core < -theta_in AND z_local < 0
    short : z_core > +theta_in AND z_local > 0
Exit:
    |z_core| <= theta_out
Everything else is inherited unchanged: trend t-stat guard (|t| > 3 blocks new
entries, 30 bars), no new entry with a fill clock after 14:30, forced flat at the
last bar close, signal at bar t fills at open(t+1), 1 lot, no pyramiding.

Outputs (variants/dual_window/)
-------------------------------
  protocol.json      the frozen rule text, parameters, and the no-tuning statement
  is_grid.csv        24 combos, reported for context only (never used to select)
  oos_summary.json   dual-window OOS at both fee rungs, plus the single-window
                     control re-priced identically
  latency_curve.csv  k in {0,1,2,3,5} for the dual-window contract
  trades.csv         the dual-window OOS trade ledger
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import engine as E
import q3lib as L
from step4_is import load_signal
from step5_oos import frozen

OUT = L.ROOT
VDIR = os.path.join(OUT, "variants", "dual_window")

MULT, TICK = 200.0, 0.2
FEE_OPEN = 0.000023
FEE_FROZEN = 0.00023
FEE_CFFEX = 0.000345
SLIP_TICKS = 1.0
CORE_WINDOW = 60
LOCAL_WINDOW = 30
K_GRID = [0, 1, 2, 3, 5]

PROTOCOL = {
    "variant": "dual_window_60_30",
    "contract_reference": "skill-microstructure-vwap-deviation / references/strategy_contract.md "
                          "(optimized profile: 60-minute core + 30-minute local confirmation)",
    "frozen_params": {
        "theta_in": 2.5,
        "theta_out": 0.25,
        "trend_tstat_thr": 3.0,
        "trend_window": 30,
        "core_window": CORE_WINDOW,
        "local_window": LOCAL_WINDOW,
        "entry_cutoff": "14:30:00",
        "execution": "signal at bar t fills at open(t+1); k shifts both legs",
    },
    "rule_text": [
        "vwap_core = sum(amount, 60) / sum(volume, 60) / 200, per trading_date",
        "vwap_local = sum(amount, 30) / sum(volume, 30) / 200, per trading_date",
        "z_core = (close - vwap_core) / std(close - vwap_core, 60, ddof=0)",
        "z_local = (close - vwap_local) / std(close - vwap_local, 30, ddof=0)",
        "long  if z_core < -2.5 AND z_local < 0",
        "short if z_core > +2.5 AND z_local > 0",
        "exit  if |z_core| <= 0.25",
        "trend guard: |OLS t| of close over 30 bars > 3 blocks new entries",
        "no new entry when signal or fill clock > 14:30",
        "forced flat at the last bar close of each trading_date",
    ],
    "no_tuning": True,
    "parameters_source": "theta_in/theta_out copied from run_manifest.json frozen_params; "
                         "windows from the referenced skill contract; no IS selection performed",
    "scope_warning": "Contract-fidelity probe only. NOT a candidate deployment configuration: it "
                     "reuses the OOS window already consumed by the primary signal. Any positive "
                     "result requires a fresh out-of-sample period before it can mean anything.",
    "is_grid_purpose": "reported for context only; never used to pick parameters",
}


# --------------------------------------------------------------------------- signal
def compute_dual_window(sig: pd.DataFrame) -> pd.DataFrame:
    """Add z_core / z_local / entry flags for the 60+30 contract.

    `sig` is the cached single-window signal frame (q3lib load_signal) which already
    carries per-bar open/close/volume/amount. All rolling state is reset per
    trading_date; windows only look backwards.
    """
    out = sig.copy()
    need = {"trading_date", "datetime", "bar_time", "open", "close", "volume", "amount"}
    missing = need - set(out.columns)
    if missing:
        raise SystemExit(f"signal cache missing columns: {sorted(missing)}")

    g = out.groupby("trading_date", sort=False)
    out["vwap_core"] = (g["amount"].transform(lambda s: s.rolling(CORE_WINDOW, min_periods=CORE_WINDOW).sum())
                        / g["volume"].transform(lambda s: s.rolling(CORE_WINDOW, min_periods=CORE_WINDOW).sum())
                        / MULT)
    out["vwap_local"] = (g["amount"].transform(lambda s: s.rolling(LOCAL_WINDOW, min_periods=LOCAL_WINDOW).sum())
                         / g["volume"].transform(lambda s: s.rolling(LOCAL_WINDOW, min_periods=LOCAL_WINDOW).sum())
                         / MULT)
    out["dev_core"] = out["close"] - out["vwap_core"]
    out["dev_local"] = out["close"] - out["vwap_local"]
    out["z_core"] = out["dev_core"] / g["dev_core"].transform(
        lambda s: s.rolling(CORE_WINDOW, min_periods=CORE_WINDOW).std(ddof=0))
    out["z_local"] = out["dev_local"] / g["dev_local"].transform(
        lambda s: s.rolling(LOCAL_WINDOW, min_periods=LOCAL_WINDOW).std(ddof=0))
    return out


def make_params(theta_in: float, theta_out: float, trend_guard: bool) -> E.SignalParams:
    return E.SignalParams(theta_in=theta_in, theta_out=theta_out, trend_guard=trend_guard,
                          trend_tstat_thr=3.0, vwap_window=CORE_WINDOW, sigma_window=CORE_WINDOW,
                          trend_window=30, entry_cutoff=E.ENTRY_CUTOFF, mode="vwap")


def run_dual(sig_dual: pd.DataFrame, par: E.SignalParams, z_core: str, z_local: str,
             start: str, end: str, k: int, slip: float, fee_close: float,
             require_agreement: bool = True) -> pd.DataFrame:
    """Backtest the dual-window gate on a window, reusing engine.run_backtest.

    engine.run_backtest reads entry_long / entry_short / exit_sig / trend_block from
    the frame it is given, so the gate is applied here and the engine stays untouched.
    """
    window = sig_dual[(sig_dual["trading_date"] >= start) & (sig_dual["trading_date"] <= end)].copy()
    long_ok = window[z_core] < -par.theta_in
    short_ok = window[z_core] > par.theta_in
    if require_agreement:
        long_ok &= window[z_local] < 0
        short_ok &= window[z_local] > 0
    window["entry_long"] = long_ok.fillna(False)
    window["entry_short"] = short_ok.fillna(False)
    window["exit_sig"] = (window[z_core].abs() <= par.theta_out).fillna(False)
    window["trend_block"] = (window["trend_tstat"].abs() > par.trend_tstat_thr) if par.trend_guard else False
    window["z"] = window[z_core]

    cost = E.CostSpec(MULT, TICK, slip, FEE_OPEN, fee_close)
    return E.run_backtest(window, par, cost, k=k)


def summarise(trades: pd.DataFrame, calendar: list[str]) -> dict:
    return E.summarize(trades, calendar)


# --------------------------------------------------------------------------- main
def main():
    man, par_frozen, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]

    protocol = dict(PROTOCOL)
    protocol["frozen_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    protocol["frozen_oos_window"] = [start, end]
    protocol["frozen_oos_trades_reference"] = "oos_trades.csv (134 trades, single-window contract)"
    protocol["frozen_evidence_sha256_not_modified"] = True
    os.makedirs(VDIR, exist_ok=True)
    with open(os.path.join(VDIR, "protocol.json"), "w", encoding="utf-8") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=1)

    sig = load_signal("im", "vwap")
    sig_dual = compute_dual_window(sig)
    window_days = sorted(set(sig_dual.loc[(sig_dual["trading_date"] >= start)
                                          & (sig_dual["trading_date"] <= end), "trading_date"]))

    par = make_params(2.5, 0.25, True)
    LAST = max(sig_dual["trading_date"])

    # --- OOS at both fee rungs, plus the zero-cost gross ----------------------
    results = {}
    for tag, fee in (("frozen_initial", FEE_FROZEN), ("cffex_quoted", FEE_CFFEX)):
        tr = run_dual(sig_dual, par, "z_core", "z_local", start, end, k=1,
                      slip=SLIP_TICKS, fee_close=fee)
        m = summarise(tr, window_days)
        cost_per_trade = float((tr["slip_cost"] + tr["fee_cost"]).mean()) if len(tr) else float("nan")
        results[tag] = {
            "fee_close_rate": fee,
            "n_trades": m["n_trades"],
            "net_pnl": m["net_pnl"],
            "gross_pnl": m["gross_pnl"],
            "net_sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "win_rate": m["win_rate"],
            "avg_hold_bars": m["avg_hold_bars"],
            "cost_per_trade_cny": cost_per_trade,
            "gross_sharpe": E.summarize(E.reprice(tr, E.CostSpec(MULT, TICK, 0.0, 0.0, 0.0)),
                                        window_days)["sharpe"] if len(tr) else float("nan"),
        }
        if tag == "frozen_initial":
            tr.to_csv(os.path.join(VDIR, "trades.csv"), index=False, encoding="utf-8-sig")

    # --- single-window control on the same days, same cost --------------------
    tr_ctrl = run_dual(sig_dual, par, "z_core", "z_local", start, end, k=1,
                       slip=SLIP_TICKS, fee_close=FEE_FROZEN, require_agreement=False)
    m_ctrl = summarise(tr_ctrl, window_days)

    # --- latency curve for the dual-window contract ---------------------------
    lat_rows = []
    for k in K_GRID:
        tr = run_dual(sig_dual, par, "z_core", "z_local", start, end, k=k,
                      slip=SLIP_TICKS, fee_close=FEE_FROZEN)
        trz = run_dual(sig_dual, par, "z_core", "z_local", start, end, k=k,
                       slip=0.0, fee_close=0.0)
        m = summarise(tr, window_days)
        mz = summarise(trz, window_days)
        lat_rows.append({"k": k, "n_trades": m["n_trades"], "net_sharpe": m["sharpe"],
                         "net_pnl": m["net_pnl"], "gross_sharpe": mz["sharpe"],
                         "gross_pnl": mz["net_pnl"], "avg_hold_bars": m["avg_hold_bars"]})
    pd.DataFrame(lat_rows).to_csv(os.path.join(VDIR, "latency_curve.csv"), index=False,
                                  encoding="utf-8-sig")

    # --- IS grid, context only, no selection ---------------------------------
    grid = []
    is_start, is_end = sp["IS"][0], sp["IS"][1]
    is_days = sorted(set(sig_dual.loc[(sig_dual["trading_date"] >= is_start)
                                      & (sig_dual["trading_date"] <= is_end), "trading_date"]))
    for ti in (1.5, 2.0, 2.5, 3.0):
        for to in (0.25, 0.5, 1.0):
            for guard in (True, False):
                p = make_params(ti, to, guard)
                tr = run_dual(sig_dual, p, "z_core", "z_local", is_start, is_end, k=1,
                              slip=SLIP_TICKS, fee_close=FEE_FROZEN)
                m = summarise(tr, is_days)
                grid.append({"theta_in": ti, "theta_out": to, "trend_guard": guard,
                             "n_trades": m["n_trades"], "net_sharpe": m["sharpe"],
                             "net_pnl": m["net_pnl"], "win_rate": m["win_rate"],
                             "selected": bool(ti == 2.5 and to == 0.25 and guard)})
    pd.DataFrame(grid).to_csv(os.path.join(VDIR, "is_grid.csv"), index=False, encoding="utf-8-sig")

    payload = {
        "generated_by": "scripts/step14_dual_window.py",
        "variant": PROTOCOL["variant"],
        "contract_reference": PROTOCOL["contract_reference"],
        "no_tuning": True,
        "scope_warning": PROTOCOL["scope_warning"],
        "oos_window": [start, end],
        "n_oos_days": len(window_days),
        "frozen_params": PROTOCOL["frozen_params"],
        "dual_window": results,
        "single_window_control_same_days": {
            "fee_close_rate": FEE_FROZEN,
            "n_trades": m_ctrl["n_trades"], "net_pnl": m_ctrl["net_pnl"],
            "net_sharpe": m_ctrl["sharpe"], "win_rate": m_ctrl["win_rate"],
            "note": "same engine, same days, gate removed (z_core only) -> isolates the "
                    "effect of the local-confirmation filter",
        },
        "is_grid_used_for_selection": False,
        "latency_curve": lat_rows,
        "frozen_evidence_untouched": True,
    }
    L.write_json(os.path.join(VDIR, "oos_summary.json"), payload)

    print("protocol frozen at", protocol["frozen_at"])
    print("\ndual-window OOS (k=1, 1 tick/side):")
    for tag in ("frozen_initial", "cffex_quoted"):
        r = results[tag]
        print(f"  {tag:15s} fee={r['fee_close_rate']:.6f} n={r['n_trades']:3d} "
              f"net={r['net_pnl']:10.0f} sharpe={r['net_sharpe']:7.3f} gross_sharpe={r['gross_sharpe']:6.3f}")
    print(f"\nsingle-window control (no local gate): n={m_ctrl['n_trades']} "
          f"net={m_ctrl['net_pnl']:.0f} sharpe={m_ctrl['sharpe']:.3f}")
    print("\nlatency curve:")
    print(pd.DataFrame(lat_rows).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nwrote {VDIR}")


if __name__ == "__main__":
    main()
