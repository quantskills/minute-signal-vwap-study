"""Step 7 - AG robustness transfer (frozen IM parameters and guards, no re-tuning).

AG cost model follows ../AG成本校准研究/README.md §4-5: baseline 2 tick round trip (30 CNY/lot,
i.e. 1 tick per side) plus the 万0.5 fee scenario on both legs. Same calendar OOS window as IM.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import engine as E
import q3lib as L
from step4_is import load_signal, with_params
from step5_oos import frozen
from step6_sensitivity import PAL, style

OUT = L.ROOT
MULT_AG, TICK_AG = 15.0, 1.0
FEE_AG = 0.00005      # 万0.5 per side (AG cost calibration scenario)
SLIP_AG_BASE = 1.0    # tick per side -> 2 tick round trip = 30 CNY/lot baseline


def ag_cost(slip=SLIP_AG_BASE, fee=FEE_AG):
    return E.CostSpec(MULT_AG, TICK_AG, slip, fee, fee)


def _json_safe(o):
    """Recursively replace NaN floats with None so the output is strict JSON."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def main():
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    ZERO_AG = E.CostSpec(MULT_AG, TICK_AG, 0.0, 0.0, 0.0)

    sig = with_params(load_signal("ag", "vwap"), par)
    window = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    calendar = sorted(window["trading_date"].unique())
    cache = {}

    def trades_for(k):
        if k not in cache:
            cache[k] = E.run_backtest(window, par, ZERO_AG, k=k)
        return cache[k]

    def run(k, cost):
        tr = E.reprice(trades_for(k), cost)
        return tr, E.summarize(tr, calendar)

    b0_cost = E.CostSpec(MULT_AG, TICK_AG, 0.0, 0.0, 0.0)
    _, b0 = run(0, b0_cost)

    rows = []
    for k in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]:
        tr, m = run(k, ag_cost())
        _, mg = run(k, b0_cost)
        trf, mf = run(k, ag_cost(fee=0.0))
        rows.append({
            "k": k, "sharpe_net": m["sharpe"], "net_pnl": m["net_pnl"], "gross_pnl": m["gross_pnl"],
            "slip_cost": m["slip_cost"], "fee_cost": m["fee_cost"], "n_trades": m["n_trades"],
            "win_rate": m["win_rate"], "max_drawdown": m["max_drawdown"],
            "sharpe_fee0": mf["sharpe"], "net_pnl_fee0": mf["net_pnl"],
            "sharpe_zerocost_k": mg["sharpe"], "net_pnl_zerocost_k": mg["net_pnl"],
            "retention_vs_B0": (m["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else np.nan,
            "retention_zerocost_vs_B0": (mg["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else np.nan,
            "note": "k=0 same-bar close fill, idealized / NOT achievable" if k == 0 else "achievable (open of bar t+k)",
        })
    lat = pd.DataFrame(rows)
    lat.to_csv(os.path.join(OUT, "latency_curve_ag.csv"), index=False, encoding="utf-8-sig")

    tr1, m1 = run(1, ag_cost())
    tr1.to_csv(os.path.join(OUT, "oos_trades_ag.csv"), index=False, encoding="utf-8-sig")

    # --- why the transfer fails: gross-edge decomposition ---------------------
    def gross_diag(lo, hi):
        w = sig[(sig["trading_date"] >= lo) & (sig["trading_date"] <= hi)]
        tr = E.run_backtest(w, par, ZERO_AG, k=1)
        if not len(tr):
            return {}
        tr = tr.copy()
        tr["crosses_pause"] = (tr["entry_bar_time"] < "09:01:00") & (tr["exit_bar_time"] >= "09:01:00")
        g = tr.groupby("crosses_pause")["net_pnl"].agg(["sum", "size", "mean"])
        return {
            "window": [lo, hi], "n_trades": int(len(tr)),
            "gross_pnl": float(tr["net_pnl"].sum()), "gross_per_trade": float(tr["net_pnl"].mean()),
            "gross_by_dir": json.loads(tr.groupby("dir")["net_pnl"].agg(["sum", "size", "mean"]).to_json(orient="index")),
            "crosses_0230_0901_pause": {str(k): {kk: float(vv) if kk != "size" else int(vv) for kk, vv in v.items()}
                                        for k, v in g.to_dict(orient="index").items()},
            "note": "zero-cost, k=1: shows the gross edge before any latency/cost; 'crosses_0230_0901_pause' "
                    "splits trades whose holding period spans the 02:30->09:01 daily break",
        }

    ag_gross_is = gross_diag("20220801", "20250930")
    ag_gross_oos = gross_diag(start, end)

    im = json.load(open(os.path.join(OUT, "sensitivity_im.json"), encoding="utf-8"))
    im_lat = pd.DataFrame(im["latency_curve"])
    im_ret = im["value_retention"]

    compare = {
        "IM": {
            "B0_sharpe_k0_zerocost": im_ret["B0_sharpe"],
            "sharpe_k1_frozen_cost": im_ret["net_sharpe_frozen_cost"],
            "value_retention_vs_B0": im_ret["value_retention_vs_B0"],
            "zerocost_retention_by_k": dict(zip(im_lat["k"], im_lat["retention_zerocost_vs_B0"].round(4))),
            "half_life_k_zerocost": None,
            "latency_shape_note": ("zero-cost gross Sharpe vs k is NON-monotonic (recovers at k>=4, e.g. k=8 retains "
                                   "~76% of B0), so a single half-life is not a valid summary; see latency_curve_im.csv"),
            "gross_per_trade_cny": im_ret["gross_per_trade_cny"],
            "cost_per_trade_cny": im_ret["total_cost_per_trade_cny"],
        },
        "AG": {
            "B0_sharpe_k0_zerocost": b0["sharpe"],
            "sharpe_k1_baseline_cost": m1["sharpe"],
            "net_pnl_k1_baseline_cost": m1["net_pnl"],
            "n_trades_k1": m1["n_trades"],
            "value_retention_vs_B0": (m1["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
            "zerocost_retention_by_k": dict(zip(lat["k"], lat["retention_zerocost_vs_B0"].round(4))),
            "half_life_k_zerocost": None,
            "gross_per_trade_cny": (m1["gross_pnl"] / m1["n_trades"]) if m1["n_trades"] else None,
            "cost_per_trade_cny": ((m1["slip_cost"] + m1["fee_cost"]) / m1["n_trades"]) if m1["n_trades"] else None,
            "cost_model": {"slip_ticks_per_side": SLIP_AG_BASE, "round_trip_ticks": 2 * SLIP_AG_BASE,
                           "fee_rate_per_side": FEE_AG, "source": "AG成本校准研究 README §4-5 "
                           "(2 tick baseline = 30 CNY/lot + 万0.5 fee scenario)"},
        },
    }

    # decay comparison plot
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    style(ax, fig)
    ax.plot(im_lat["k"], im_lat["sharpe_zerocost_k"], "-o", color=PAL["s1"], label="IM gross Sharpe (zero cost)")
    ax.plot(lat["k"], lat["sharpe_zerocost_k"], "-s", color=PAL["s2"], label="AG gross Sharpe (zero cost)")
    ax.plot(im_lat["k"], im_lat["sharpe_net"], "--o", color=PAL["danger"], alpha=0.85,
            label="IM net Sharpe (1 tick/side + published fees)")
    ax.plot(lat["k"], lat["sharpe_net"], "--s", color=PAL["warning"], alpha=0.85,
            label="AG net Sharpe (2 tick RT + 万0.5)".replace("万0.5", "0.5bp fee"))
    ax.axhline(0, color=PAL["muted"], lw=1)
    ax.set_xlabel("fill latency k (bars)")
    ax.set_ylabel("OOS Sharpe (daily PnL, x sqrt(252))")
    ax.set_title("Latency response: IM vs AG under the same frozen contract (OOS window)")
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 8, 10, 12])
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(PAL["muted"])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "latency_decay_im_vs_ag.png"), facecolor=PAL["bg"])
    plt.close(fig)

    out = {"oos_window": [start, end], "frozen_params_transferred": par.as_dict(),
           "ag_latency_curve": json.loads(lat.to_json(orient="records")),
           "comparison": compare,
           "ag_gross_edge_diagnostic": {"IS": ag_gross_is, "OOS": ag_gross_oos},
           "retention_definition_note": ("value retention = net Sharpe / B0 Sharpe. For AG the B0 (k=0, zero cost) "
                                         "Sharpe is negative, i.e. there is no positive value to retain, so the ratio "
                                         "is reported as n/a instead of a meaningless negative percentage."),
           "ag_trading_note": ("AG bars include the night session 21:01-02:30 mapped into the next trading_date; "
                               "the 14:30 entry guard and 15:00 force-flat stay on the same trading_date, so night "
                               "positions are held into the day session of that trading_date.")}
    L.write_json(os.path.join(OUT, "ag_robustness.json"), _json_safe(out))

    print("AG B0 (k=0, zero cost): sharpe %.4f net %.0f trades %d" % (b0["sharpe"], b0["net_pnl"], b0["n_trades"]))
    print(lat[["k", "sharpe_net", "net_pnl", "n_trades", "sharpe_zerocost_k", "net_pnl_zerocost_k",
               "retention_vs_B0"]].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(json.dumps(compare, ensure_ascii=False, indent=1)[:800])
    print("\nAG gross edge diagnostic (zero cost):")
    print(json.dumps({"IS": ag_gross_is, "OOS": ag_gross_oos}, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
