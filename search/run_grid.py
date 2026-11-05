"""L1 search over IM: timeframes x thresholds x exit rules x trend guard.

Discipline
----------
- IS only (2022-08-01 .. 2025-09-30). The OOS window is never read here; that is what
  `validate.py` does, once per surviving candidate.
- Every run is appended to `search_log.csv`. The row count IS the trial count, and the
  report must quote it: under a global null, P(at least one |t|>2) ~ 1-(0.95)^N.
- The frozen study's 200-trade floor is NOT used as a hard filter here, because that floor
  is what hid the better IS configuration (θ=3.0/0.5 scored -0.473 vs the selected -1.115).
  Trade count is reported instead, and the validator applies its own floor.
- The ranking metric is `edge_minus_cost_bp` = gross per trade in bp of notional minus the
  round-trip cost in bp, because that is the quantity that decides deployability. Net Sharpe
  is reported alongside for continuity with the frozen report.

Cost model per trade (round trip, 1 lot):
    slip   = 2 * slip_ticks * tick / price          (relative)
    fees   = fee_open + fee_close                   (relative to notional)
    cost_bp = (slip + fees) * 1e4
Gross per trade in bp = mean(gross_pnl) / mean(notional) * 1e4.
"""
from __future__ import annotations

import itertools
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

OUT = HERE
IS_START, IS_END = "20220801", "20250930"
FEE_OPEN = 0.000023
FEE_FROZEN = 0.00023
SLIP_TICKS = 1.0

TIMEFRAMES = [1, 5, 15]
THETA_IN = [2.5, 3.0, 3.5, 4.0]
THETA_OUT = [0.25, 0.5, 1.0]
EXIT_RULES = [
    ("z_only", None),
    ("time_stop", 10),
    ("time_stop", 20),
    ("fixed_stop", 100),
]
GUARDS = [True, False]


def load_bars(timeframe: int) -> pd.DataFrame:
    if timeframe == 1:
        df = R.load_dominant("IM")
        return df
    return R.resample(R.load_dominant("IM"), timeframe)


def make_params(theta_in: float, theta_out: float, guard: bool, timeframe: int) -> E.SignalParams:
    # windows are in BARS; to keep the same wall-clock lookback across timeframes we scale
    # the rolling windows by the bar multiple (30 one-minute bars = 30 minutes)
    mult = max(1, timeframe)
    win = max(6, 30 // mult)
    return E.SignalParams(theta_in=theta_in, theta_out=theta_out, trend_guard=guard,
                          trend_tstat_thr=3.0, vwap_window=win, sigma_window=win,
                          trend_window=win, entry_cutoff=E.ENTRY_CUTOFF, mode="vwap")


def evaluate(sig: pd.DataFrame, params: E.SignalParams, cost: E.CostSpec,
             rule: dict, calendar: list[str]) -> dict:
    tr = V2.run_backtest_v2(sig, params, cost, k=1, exit_rule=rule)
    if not len(tr):
        return {"n_trades": 0, "net_pnl": 0.0, "gross_pnl": 0.0, "net_sharpe": float("nan"),
                "gross_per_trade": float("nan"), "gross_bp": float("nan"),
                "cost_bp": float("nan"), "edge_minus_cost_bp": float("nan"),
                "win_rate": float("nan"), "avg_hold": float("nan")}
    m = E.summarize(tr, calendar)
    gpt = float(tr["gross_pnl"].mean())
    notional = float(tr["notional_entry"].mean())
    gross_bp = gpt / notional * 1e4
    price = notional / cost.multiplier
    cost_bp = (2 * SLIP_TICKS * cost.tick / price + FEE_OPEN + FEE_FROZEN) * 1e4
    return {
        "n_trades": int(m["n_trades"]), "net_pnl": m["net_pnl"], "gross_pnl": m["gross_pnl"],
        "net_sharpe": m["sharpe"], "gross_per_trade": gpt, "gross_bp": gross_bp,
        "cost_bp": cost_bp, "edge_minus_cost_bp": gross_bp - cost_bp,
        "win_rate": m["win_rate"], "avg_hold": m["avg_hold_bars"],
    }


def main() -> int:
    rows = []
    cache: dict[int, tuple[pd.DataFrame, list[str]]] = {}

    for tf in TIMEFRAMES:
        bars = load_bars(tf)
        is_bars = bars[(bars["trading_date"] >= IS_START) & (bars["trading_date"] <= IS_END)]
        calendar = sorted(is_bars["trading_date"].unique())
        cache[tf] = (is_bars, calendar)
        print(f"[tf={tf}m] IS bars={len(is_bars)} days={len(calendar)}", flush=True)

        for theta_in, theta_out, (rule_kind, rule_val), guard in itertools.product(
                THETA_IN, THETA_OUT, EXIT_RULES, GUARDS):
            par = make_params(theta_in, theta_out, guard, tf)
            sig = E.compute_signal(is_bars, 200.0, par)
            rule = V2.parse_exit_rule(rule_kind, rule_val)
            cost = E.CostSpec(200.0, 0.2, SLIP_TICKS, FEE_OPEN, FEE_FROZEN)
            r = evaluate(sig, par, cost, rule, calendar)
            rows.append({
                "tf_min": tf, "theta_in": theta_in, "theta_out": theta_out,
                "guard": guard, "exit_kind": rule_kind, "exit_value": rule_val,
                "win_bars": par.vwap_window, **r,
            })
        print(f"  -> {len(rows)} rows so far", flush=True)

    log = pd.DataFrame(rows)
    log["passes_gross_gt_cost"] = log["edge_minus_cost_bp"] > 0
    log["trial_id"] = np.arange(1, len(log) + 1)
    log.to_csv(os.path.join(OUT, "search_log.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "generated_by": "search/run_grid.py",
        "is_window": [IS_START, IS_END],
        "n_trials": int(len(log)),
        "grid": {"timeframes": TIMEFRAMES, "theta_in": THETA_IN, "theta_out": THETA_OUT,
                 "exit_rules": [f"{k}({v})" if v is not None else k for k, v in EXIT_RULES],
                 "guards": GUARDS},
        "multiple_testing": {
            "expected_false_positives_at_p05": round(0.05 * len(log), 2),
            "note": "under a global null, P(at least one |t|>2) ~ 1-(0.95)^N; every survivor "
                    "must therefore pass the cross-instrument and forward checks before it "
                    "can be called executable",
        },
        "n_passing_gross_gt_cost": int(log["passes_gross_gt_cost"].sum()),
        "best_by_edge": json.loads(
            log.sort_values("edge_minus_cost_bp", ascending=False).head(10).to_json(orient="records")),
        "note_trade_count_floor": "no 200-trade floor here on purpose: that floor is what hid "
                                  "the better IS configuration in the frozen study",
    }
    with open(os.path.join(OUT, "search_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print(f"\n{len(log)} trials; {int(log['passes_gross_gt_cost'].sum())} with gross_bp > cost_bp")
    print("\ntop 12 by edge_minus_cost_bp:")
    cols = ["tf_min", "theta_in", "theta_out", "guard", "exit_kind", "exit_value", "n_trades",
            "net_sharpe", "gross_bp", "cost_bp", "edge_minus_cost_bp"]
    print(log.sort_values("edge_minus_cost_bp", ascending=False).head(12)[cols]
          .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
