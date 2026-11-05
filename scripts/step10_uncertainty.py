"""Step 10 - uncertainty quantification for the peer-review acceptance conditions.

F-02: bootstrap 95% CI / t-stats for the OOS Sharpe ratios and for the value-retention
ratios (all Sharpe ratios are point estimates whose intervals cross 0).
F-06 reinforcement: morning vs afternoon entry legs, stability across the two OOS halves.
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
MULT, TICK = 200.0, 0.2
FEE_OPEN, FEE_CLOSE = 0.000023, 0.00023
N_BOOT = 10_000
SEED = 20261026


def _annual_sharpe(daily: np.ndarray) -> float:
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan


def _t_stat(sharpe_annual: float, n_days: int) -> float:
    """t-stat of the daily mean PnL: annualized Sharpe / sqrt(252) * sqrt(n_days)."""
    return float(sharpe_annual / np.sqrt(252) * np.sqrt(n_days))


def _bootstrap(rng, daily: np.ndarray, n=N_BOOT):
    n_d = len(daily)
    out = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, n_d, n_d)
        out[b] = _annual_sharpe(daily[idx])
    return out


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, float) and (o != o):
        return None
    return o


def main():
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    sig = with_params(load_signal("im", "vwap"), par)
    window = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    calendar = sorted(window["trading_date"].unique())
    n_d = len(calendar)
    rng = np.random.default_rng(SEED)

    zero = E.CostSpec(MULT, TICK, 0.0, 0.0, 0.0)
    cache = {}

    def trades_for(k):
        if k not in cache:
            cache[k] = E.run_backtest(window, par, zero, k=k)
        return cache[k]

    def scenario(k, slip, fee_o, fee_c):
        tr = E.reprice(trades_for(k), E.CostSpec(MULT, TICK, slip, fee_o, fee_c))
        return tr, E.daily_pnl(tr, calendar)

    tr_net, d_net = scenario(1, 1.0, FEE_OPEN, FEE_CLOSE)   # frozen / published cost
    _, d_gross = scenario(1, 0.0, 0.0, 0.0)                  # k=1 zero cost
    _, d_b0 = scenario(0, 0.0, 0.0, 0.0)                     # B0 idealized
    _, d_b1 = scenario(1, 1.0, 0.00005, 0.00005)             # B1: 1 tick + 万0.5 both legs
    _, d_slip = scenario(1, 1.0, 0.0, 0.0)                   # slip only, zero fee

    sharpe_ci = {}
    for name, d in [("net_published_cost_k1", d_net), ("gross_k1_zerocost", d_gross),
                    ("B0_k0_zerocost", d_b0), ("B1_1tick_0.5bp_both_legs", d_b1),
                    ("slip_only_zerofee", d_slip)]:
        arr = d.to_numpy(dtype=float)
        sh = _annual_sharpe(arr)
        boot = _bootstrap(rng, arr)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sharpe_ci[name] = {"sharpe": sh, "t_stat_daily_mean": _t_stat(sh, n_d),
                           "ci95": [float(lo), float(hi)], "crosses_zero": bool(lo <= 0 <= hi)}

    daily = {"net": d_net.to_numpy(), "gross": d_gross.to_numpy(), "b0": d_b0.to_numpy(),
             "b1": d_b1.to_numpy(), "slip": d_slip.to_numpy()}
    retention_ci = {}
    for name, (num, den) in [("latency_only", ("gross", "b0")),
                             ("slippage_only", ("slip", "b0")),
                             ("B1_vs_B0", ("b1", "b0")),
                             ("published_vs_B0", ("net", "b0"))]:
        pt = _annual_sharpe(daily[num]) / _annual_sharpe(daily[den])
        outs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, n_d, n_d)
            s_den = _annual_sharpe(daily[den][idx])
            outs[b] = _annual_sharpe(daily[num][idx]) / s_den if s_den and s_den > 0 else np.nan
        lo, hi = np.nanpercentile(outs, [2.5, 97.5])
        retention_ci[name] = {"point_estimate": float(pt), "ci95": [float(lo), float(hi)],
                              "crosses_zero": bool(lo <= 0 <= hi)}

    # morning vs afternoon legs, OOS halves (F-06 reinforcement)
    tr = tr_net.copy()
    tr["leg"] = np.where(tr["entry_bar_time"] < "12:00:00", "morning", "afternoon")
    split = len(calendar) // 2
    halves = [("oos_half_1", calendar[:split]), ("oos_half_2", calendar[split:])]
    legs = []
    for hname, hcal in halves:
        sub = tr[tr["trading_date"].isin(hcal)]
        for leg, g in sub.groupby("leg"):
            d = E.daily_pnl(g, hcal)
            legs.append({"window": hname, "leg": leg, "n_days": int(len(hcal)),
                         "n_trades": int(len(g)), "sharpe": _annual_sharpe(d.to_numpy(dtype=float)),
                         "net_pnl": float(g["net_pnl"].sum())})
    legs.append({"note": "entry_bar_time < 12:00 = morning leg; >= 13:01 = afternoon leg (14:30 guard "
                         "stops later entries); each half uses its own trading days as the Sharpe "
                         "calendar, zero-PnL days included; n_trades per cell is small"})

    # per-k CIs are computed by step6 and stored point-by-point in latency_curve_im.csv;
    # record coverage here so a reader who only opens this file still sees they exist.
    lat_path = os.path.join(OUT, "latency_curve_im.csv")
    if not os.path.exists(lat_path):
        raise SystemExit("latency_curve_im.csv not found: run step6_sensitivity.py before step10_uncertainty.py")
    lat = pd.read_csv(lat_path, encoding="utf-8-sig")
    lat_cols = {"net_ci_lo", "net_ci_hi", "net_ci_crosses_zero",
                "gross_ci_lo", "gross_ci_hi", "gross_ci_crosses_zero"}
    missing_lat = lat_cols - set(lat.columns)
    if missing_lat:
        raise SystemExit(f"latency_curve_im.csv missing columns: {sorted(missing_lat)}")
    lat_ci_pointer = {
        "source_file": "latency_curve_im.csv",
        "source_script": "scripts/step6_sensitivity.py",
        "n_k": int(len(lat)),
        "k_values": [int(v) for v in lat["k"]],
        "net_ci_all_cross_zero": bool(lat["net_ci_crosses_zero"].all()),
        "gross_ci_all_cross_zero": bool(lat["gross_ci_crosses_zero"].all()),
        "note": ("Per-k 95% bootstrap CIs (10,000 resamples, seed 20261026+k) are stored point-by-point "
                 "in latency_curve_im.csv (net_ci_lo/hi, gross_ci_lo/hi); this pointer records coverage "
                 "only and deliberately does not duplicate the numbers."),
    }

    out = {
        "method": {"bootstrap_resamples": N_BOOT, "seed": SEED,
                   "resample_unit": "daily net PnL, iid with replacement",
                   "sharpe_definition": "mean/std of daily PnL x sqrt(252), zero-PnL days included",
                   "t_stat_definition": "annualized Sharpe / sqrt(252) * sqrt(n_days); t-stat of the daily mean",
                   "oos_window": [start, end], "n_days": n_d},
        "sharpe_ci": sharpe_ci,
        "retention_ratio_ci": retention_ci,
        "morning_afternoon_half_stability": legs,
        "latency_k_ci_pointer": lat_ci_pointer,
        "note": ("All Sharpe ratios and retention ratios are POINT ESTIMATES; the 95% bootstrap intervals "
                 "of the Sharpe ratios cross 0 "
                 f"(net t={sharpe_ci['net_published_cost_k1']['t_stat_daily_mean']:.2f}, "
                 f"gross k=1 zero-cost t={sharpe_ci['gross_k1_zerocost']['t_stat_daily_mean']:.2f}), so they "
                 "cannot support a 'how much value latency vs slippage vs fee each took' decomposition. The "
                 "cost arithmetic (cost/edge = 1.49; break-even fee <= 万1.30 at 1 tick slippage) is an "
                 "identity that does not depend on significance and remains the robust pillar of the "
                 "negative conclusion."),
    }
    L.write_json(os.path.join(OUT, "uncertainty_im.json"), _json_safe(out))
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3200])


if __name__ == "__main__":
    main()
