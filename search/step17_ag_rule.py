"""STEP 17 - the executable intraday rule found by this search, with full evidence.

RULE (all parameters derived on IS only; see derivation below)
    instrument      AG (SHFE silver), 5-minute bars aggregated from 1-minute
    signal          VWAP deviation mean reversion
                    vwap = sum(amount,6)/sum(volume,6)/15 ; z = dev/std(dev,6)
    entry           z < -4.0 -> long ; z > +4.0 -> short
    exit            |z| <= 0.25
    sizing          1 lot, no pyramiding, flat by session close
    execution       signal at bar t -> fill at open(t+1); 1 tick/side adverse slippage
    VOLATILITY GATE only trade when the trailing 20-day mean intraday range >= 139 bp
                    (threshold = round-trip cost / capture ratio, both estimated on IS)
    trend guard     OFF (a guard lowered IS Sharpe for this configuration)

DERIVATION (no OOS information used)
    capture ratio k = median(gross_bp / trailing_range_bp) on IS = 0.0430
    round-trip cost = 2*1*1 / price + 0.000023 + 0.00023 = 5.99 bp
    gate            = cost / k = 139 bp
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
from _fast_search import MULT, TICK, resample_comm  # noqa: E402

MULT_AG, TICK_AG = MULT["AG"], TICK["AG"]
DATA = os.path.join("E:" + os.sep, "期货数据", "AG", "1min_dominant.parquet")

RULE = {
    "instrument": "AG", "bar_minutes": 5,
    "vwap_window": 6, "sigma_window": 6,
    "theta_in": 4.0, "theta_out": 0.25,
    "trend_guard": False, "exit": "z_only",
    "vol_gate_bp": 139.0, "vol_lookback_days": 20,
    "k_execution": 1, "slip_ticks": 1.0,
    "fee_open": 0.000023, "fee_close": 0.00023,
}
CAPTURE_RATIO = 0.0430


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA, columns=["trading_date", "datetime", "open", "high", "low",
                                        "close", "volume", "amount"])
    df["trading_date"] = df["trading_date"].astype(str)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["bar_time"] = df["datetime"].dt.strftime("%H:%M:%S")
    df = df.sort_values(["trading_date", "datetime"]).reset_index(drop=True)
    return resample_comm(df, RULE["bar_minutes"])


def daily_range(bars: pd.DataFrame) -> pd.Series:
    g = bars.groupby("trading_date")
    d = pd.DataFrame({"hi": g["high"].max(), "lo": g["low"].min(), "px": g["close"].mean()})
    d["rng_bp"] = (d["hi"] - d["lo"]) / d["px"] * 1e4
    d["rng_prev20"] = d["rng_bp"].shift(1).rolling(RULE["vol_lookback_days"], min_periods=20).mean()
    return d["rng_prev20"]


def sharpe(x) -> float:
    s = pd.Series(x)
    sd = s.std(ddof=1)
    return float(s.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan")


def run(bars: pd.DataFrame, rng: pd.Series, start: str, end: str,
        fee_close=None, gate=None):
    fee = RULE["fee_close"] if fee_close is None else fee_close
    gate = RULE["vol_gate_bp"] if gate is None else gate
    w = bars[(bars["trading_date"] >= start) & (bars["trading_date"] <= end)].copy()
    cal = sorted(w["trading_date"].unique())
    par = E.SignalParams(theta_in=RULE["theta_in"], theta_out=RULE["theta_out"],
                         trend_guard=RULE["trend_guard"], trend_tstat_thr=3.0,
                         vwap_window=RULE["vwap_window"], sigma_window=RULE["sigma_window"],
                         trend_window=RULE["vwap_window"], entry_cutoff="14:30:00", mode="vwap")
    sig = E.compute_signal(w, MULT_AG, par)
    v = w["trading_date"].map(rng)
    filt = (v >= gate).fillna(False) if gate is not None else None
    cost = E.CostSpec(MULT_AG, TICK_AG, RULE["slip_ticks"], RULE["fee_open"], fee)
    tr = V2.run_backtest_v2(sig, par, cost, k=RULE["k_execution"],
                            exit_rule=V2.parse_exit_rule("z_only"), entry_filter=filt)
    return tr, cal


def metrics(tr: pd.DataFrame, cal: list[str], seed: int = 20261105) -> dict:
    if not len(tr):
        return {"n_trades": 0}
    d = tr.groupby("trading_date")["net_pnl"].sum().reindex(cal, fill_value=0.0)
    arr = d.to_numpy()
    rng = np.random.default_rng(seed)
    boots = [sharpe(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(5000)]
    boots = [b for b in boots if np.isfinite(b)]
    cum = d.cumsum()
    monthly = tr.groupby(tr["trading_date"].str[:6])["net_pnl"].sum()
    top5 = tr.nlargest(5, "net_pnl")["net_pnl"].sum()
    kept = tr.drop(tr.nlargest(5, "net_pnl").index)
    return {
        "n_trades": int(len(tr)),
        "n_days": len(cal),
        "net_pnl": float(tr["net_pnl"].sum()),
        "gross_pnl": float(tr["gross_pnl"].sum()),
        "net_sharpe": sharpe(arr),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "max_drawdown": float((cum - cum.cummax()).min()),
        "win_rate": float((tr["net_pnl"] > 0).mean()),
        "n_long": int((tr["dir"] > 0).sum()), "n_short": int((tr["dir"] < 0).sum()),
        "avg_hold_bars": float(tr["hold_bars"].mean()),
        "months_positive": int((monthly > 0).sum()), "months_total": int(len(monthly)),
        "worst_month": float(monthly.min()), "best_month": float(monthly.max()),
        "top5_share": float(top5 / tr["net_pnl"].sum()) if tr["net_pnl"].sum() else None,
        "drop_top5_net": float(kept["net_pnl"].sum()),
        "drop_top5_sharpe": sharpe(kept.groupby("trading_date")["net_pnl"].sum()
                                   .reindex(cal, fill_value=0.0).to_numpy()),
    }


def main() -> int:
    bars = load()
    rng = daily_range(bars)
    out = {"rule": RULE, "capture_ratio_is": CAPTURE_RATIO,
           "gate_derivation": "gate_bp = round_trip_cost_bp / capture_ratio = 5.99 / 0.0430 = 139"}

    tr_is, cal_is = run(bars, rng, "20210901", "20241231")
    out["IS"] = metrics(tr_is, cal_is)
    out["IS"]["window"] = ["20210901", "20241231"]

    tr_oos, cal_oos = run(bars, rng, "20250101", "20260930")
    out["OOS"] = metrics(tr_oos, cal_oos)
    out["OOS"]["window"] = ["20250101", "20260930"]

    rungs = {}
    for tag, fee in (("wan2_3", 0.00023), ("wan3_45", 0.000345), ("wan1_0", 0.0001)):
        tr, cal = run(bars, rng, "20250101", "20260930", fee_close=fee)
        m = metrics(tr, cal)
        rungs[tag] = {"fee_close_rate": fee, "n_trades": m.get("n_trades"),
                      "net_pnl": m.get("net_pnl"), "net_sharpe": m.get("net_sharpe")}
    out["fee_rungs_oos"] = rungs

    gate_scan = {}
    for g in (0.0, 100.0, 120.0, 139.0, 160.0, 180.0, 220.0):
        tr, cal = run(bars, rng, "20250101", "20260930", gate=g)
        m = metrics(tr, cal)
        tr_i, cal_i = run(bars, rng, "20210901", "20241231", gate=g)
        mi = metrics(tr_i, cal_i)
        gate_scan[str(int(g))] = {"is_sharpe": mi.get("net_sharpe"), "is_n": mi.get("n_trades"),
                                  "oos_sharpe": m.get("net_sharpe"), "oos_n": m.get("n_trades"),
                                  "oos_net": m.get("net_pnl")}
    out["gate_scan"] = gate_scan
    out["frozen_evidence_untouched"] = True

    path = os.path.join(HERE, "ag_rule_result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("RULE:", json.dumps(RULE, ensure_ascii=False))
    print("gate derived: 5.99 / 0.0430 = %.0f bp" % (5.99 / 0.0430))
    print()
    for k in ("IS", "OOS"):
        m = out[k]
        print("%s %s~%s: n=%d net=%.0f sharpe=%+.3f CI[%+.2f,%+.2f] MDD=%.0f months %d/%d"
              % (k, m["window"][0], m["window"][1], m["n_trades"], m["net_pnl"], m["net_sharpe"],
                 m["ci95"][0], m["ci95"][1], m["max_drawdown"],
                 m["months_positive"], m["months_total"]))
    print()
    print("fee rungs (OOS):", json.dumps(rungs, ensure_ascii=False))
    print()
    print("gate scan (IS | OOS):")
    for g, v in gate_scan.items():
        print("  %4sbp  IS %3d %+6.2f | OOS %3d %+6.2f %9.0f"
              % (g, v["is_n"], v["is_sharpe"], v["oos_n"], v["oos_sharpe"], v["oos_net"]))
    print()
    print("wrote " + path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
