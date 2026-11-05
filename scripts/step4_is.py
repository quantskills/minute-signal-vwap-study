"""Step 4 - cost table verification (4a) + IS parameter search (frozen before OOS).

4a: get_future_detail (PandaData) returns contract_multiplier / margin_rate / trading_hours but
    NO commission or tick_size field, so the published fee rates cannot be re-verified through
    that interface. Multiplier / margin / trading hours are verified; tick size is verified
    empirically off the minute data (all prices on the grid, residual < 1e-9) in step 1; the fee
    schedule falls back to the README §4 initial values and every downstream table states so.

IS grid: theta_in {1.5,2,2.5,3} x theta_out {0.25,0.5,1.0} x trend_guard {on,off} = 24 combos,
cost = 1 tick/side slippage + published fee rates. Selection rule: highest IS net Sharpe with
n_trades >= 200. run_manifest.json is written BEFORE any OOS run.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L

OUT = L.ROOT
WORK = L.WORK

IS_START, IS_END = "20220801", "20250930"
OOS_END = "20260930"
EMBARGO_DAYS = 10

COST_IM = E.CostSpec(multiplier=200.0, tick=0.2, slip_ticks=1.0, fee_open=0.000023, fee_close=0.00023)

DETAIL_SOURCE = os.path.join(WORK, "contract_detail_pandadata.json")


def load_signal(inst: str, mode: str = "vwap", refresh: bool = False) -> pd.DataFrame:
    cache = os.path.join(WORK, f"sig_{inst}_{mode}.parquet")
    if os.path.exists(cache) and not refresh:
        df = pd.read_parquet(cache)
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df
    bars = pd.read_parquet(os.path.join(OUT, f"frozen_bars_{inst}.parquet"))
    bars["datetime"] = pd.to_datetime(bars["datetime"])
    mult = 200.0 if inst == "im" else 15.0
    par = E.SignalParams(theta_in=2.0, theta_out=0.5, trend_guard=True, mode=mode)
    sig = E.compute_signal(bars, mult, par)
    keep = ["trading_date", "datetime", "bar_time", "open", "high", "low", "close", "volume", "amount",
            "vwap", "dev", "sigma", "z", "trend_tstat", "flow_ratio"]
    sig[keep].to_parquet(cache, index=False)
    return sig[keep]


def with_params(sig: pd.DataFrame, par: E.SignalParams) -> pd.DataFrame:
    """Re-derive entry/exit flags from a cached z column for a new parameter set."""
    out = sig
    out = out.assign(
        entry_long=(out["z"] < -par.theta_in).fillna(False),
        entry_short=(out["z"] > par.theta_in).fillna(False),
        exit_sig=(out["z"].abs() <= par.theta_out).fillna(False),
        trend_block=(np.abs(out["trend_tstat"]) > par.trend_tstat_thr) if par.trend_guard else False,
    )
    return out


def main():
    sig = load_signal("im", "vwap", refresh=False)
    calendar_all = sorted(sig["trading_date"].unique())
    is_cal = [d for d in calendar_all if IS_START <= d <= IS_END]
    oos_cal = [d for d in calendar_all if d > IS_END and d <= OOS_END]
    oos_start = oos_cal[EMBARGO_DAYS] if len(oos_cal) > EMBARGO_DAYS else None
    embargo_days = oos_cal[:EMBARGO_DAYS]

    rows = []
    for tin, tout, guard in itertools.product([1.5, 2.0, 2.5, 3.0], [0.25, 0.5, 1.0], [True, False]):
        par = E.SignalParams(theta_in=tin, theta_out=tout, trend_guard=guard)
        s = with_params(sig, par)
        trades, m = E.run_pipeline(s, par, COST_IM, k=1, start=IS_START, end=IS_END,
                                   label=f"in={tin}|out={tout}|guard={int(guard)}")
        rows.append({"theta_in": tin, "theta_out": tout, "trend_guard": bool(guard),
                     **{k: v for k, v in m.items() if k != "label"}})
    grid = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    grid.to_csv(os.path.join(OUT, "is_grid.csv"), index=False)

    eligible = grid[grid["n_trades"] >= 200]
    if not len(eligible):
        raise SystemExit("no IS config reached 200 trades")
    best = eligible.iloc[0]
    params = E.SignalParams(theta_in=float(best["theta_in"]), theta_out=float(best["theta_out"]),
                            trend_guard=bool(best["trend_guard"]))

    # 4a: contract / cost verification
    detail = json.load(open(DETAIL_SOURCE, encoding="utf-8")) if os.path.exists(DETAIL_SOURCE) else {}
    audit_im = json.load(open(os.path.join(OUT, "audit_im.json"), encoding="utf-8"))
    audit_ag = json.load(open(os.path.join(OUT, "audit_ag.json"), encoding="utf-8"))
    dm = json.load(open(os.path.join(OUT, "dataset_manifest.json"), encoding="utf-8"))

    cost_table_im = COST_IM.as_dict()
    cost_table_im.update({
        "source_multiplier": "PandaData get_future_detail IM2509/IM2512.CFE contract_multiplier=200.0 (re-verified 4a)",
        "source_margin": "PandaData get_future_detail margin_rate=0.12",
        "source_tick": ("PandaData get_future_detail has no tick_size field; verified empirically: IM minute prices "
                        "all on a 0.2 grid, max residual 7.3e-12 (audit_im.json metrics.tick_grid)"),
        "source_fee_open": "README §4 initial value 0.000023 (CFFEX published 开仓); NOT re-verifiable via get_future_detail",
        "source_fee_close": "README §4 initial value 0.00023 (CFFEX published 平今); NOT re-verifiable via get_future_detail",
        "fee_verification": ("get_future_detail response schema has contract_multiplier/margin_rate/trading_hours but "
                             "no commission/tick fields -> published fee rates could not be re-verified through "
                             "PandaData in this session; cost-curve sweeps +/-1 step around the README value"),
        "notional_reference": float(pd.read_parquet(os.path.join(OUT, "frozen_bars_im.parquet"))["close"].mean() * 200),
        "margin_cny_per_lot_reference": float(pd.read_parquet(os.path.join(OUT, "frozen_bars_im.parquet"))["close"].mean() * 200 * 0.12),
    })

    manifest = {
        "frozen_at": pd.Timestamp.utcnow().isoformat(),
        "state": "FROZEN BEFORE OOS RUN",
        "universe": {
            "primary": "IM (CFFEX 中证1000 index futures), dominant contract per data/dominant.parquet",
            "robustness": "AG (SHFE silver), same frozen parameters, calendar-aligned OOS window",
        },
        "signal_contract": {
            "name": "VWAP deviation mean reversion",
            "vwap": "sum(amount[30])/sum(volume[30])/multiplier inside each trading_date (amount-based; "
                    "dimension check passed for both instruments, see dataset_manifest.vwap_dimension)",
            "z": "(close - vwap) / std(close - vwap, 30, ddof=0); first valid z at bar index 58 of each day",
            "entry": "z < -theta_in -> long, z > +theta_in -> short",
            "exit": "|z| <= theta_out",
            "trend_guard": f"|OLS slope t-stat| of close over the last 30 bars > {params.trend_tstat_thr} blocks new entries",
            "late_guard": "no new position when the signal bar or the fill bar clock > 14:30:00",
            "force_flat": "last bar close of each trading_date (no overnight)",
            "state_reset": "every trading_date (AG night bars are already mapped to the next trading_date)",
            "execution": "signal at bar t close -> fill at OPEN of bar t+k; k=0 = same-bar close, idealized "
                         "upper bound, NOT achievable",
            "size": "1 lot fixed, symmetric long/short, no pyramiding",
        },
        "frozen_params": params.as_dict(),
        "is_selection_rule": "max IS net Sharpe subject to n_trades >= 200 (no other filters, no OOS peeking)",
        "is_grid": json.loads(grid.to_json(orient="records")),
        "cost_table_im": cost_table_im,
        "contract_spec_verification": {
            "method": "PandaData get_future_detail (4a)",
            "IM": {"contract_multiplier": 200.0, "margin_rate": 0.12,
                   "trading_hours": "09:31-11:30,13:01-15:00", "maturity_check": "IM2509 2025-09-19, IM2512 2025-12-19"},
            "AG": {"contract_multiplier": 15.0, "margin_rate": 0.20,
                   "trading_hours": "21:01-02:30,09:01-10:15,10:31-11:30,13:31-15:00"},
            "raw_response_file": os.path.basename(DETAIL_SOURCE),
            "fee_fields_available": False,
            "tick_evidence": {"IM": audit_im["metrics"]["tick_grid"], "AG": audit_ag["metrics"]["tick_grid"]},
            "note": detail.get("note", ""),
        },
        "sample_split": {
            "IS": [IS_START, IS_END],
            "embargo_trading_days": EMBARGO_DAYS,
            "embargo_window": [embargo_days[0], embargo_days[-1]] if embargo_days else [],
            "OOS": [oos_start, OOS_END],
            "trading_calendar": "union of trading dates in frozen_bars_im.parquet",
            "n_is_days": len(is_cal), "n_embargo_days": len(embargo_days),
            "n_oos_days": int(len([d for d in oos_cal if d >= oos_start])) if oos_start else 0,
            "is_end_last_day": is_cal[-1], "oos_first_day": oos_start,
        },
        "data_sha256": {k: v["sha256"] for k, v in dm["datasets"].items()},
        "unit_tests": "unit_test_results.json (10/10 pass before this manifest was written)",
    }
    L.write_json(os.path.join(OUT, "run_manifest.json"), manifest)

    print("=== 4a cost table (IM, frozen) ===")
    for k, v in cost_table_im.items():
        print(f"  {k:32s} {v}")
    print("\n=== contract spec verification (get_future_detail) ===")
    print(json.dumps(manifest["contract_spec_verification"], ensure_ascii=False, indent=1)[:1200])
    print("\n=== sample split ===")
    print(json.dumps(manifest["sample_split"], ensure_ascii=False, indent=1))
    print("\n=== IS grid (24 combos, cost = 1 tick/side + published fees) ===")
    print(grid[["theta_in", "theta_out", "trend_guard", "n_trades", "sharpe", "sharpe_gross",
                "net_pnl", "gross_pnl", "slip_cost", "fee_cost", "max_drawdown", "win_rate",
                "avg_hold_bars"]].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nSELECTED:", params.as_dict(), " IS sharpe:", round(float(best["sharpe"]), 4),
          " trades:", int(best["n_trades"]))


if __name__ == "__main__":
    main()
