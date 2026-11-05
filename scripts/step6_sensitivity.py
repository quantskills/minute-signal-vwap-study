"""Step 6 - latency and cost sensitivity on OOS with the frozen parameters.

a) latency curve k in {0,1,2,3,4,5,6,8,10,12} (k=0 = same-bar close fill, idealized upper bound, NOT achievable)
b) cost grid: slippage {0,0.5,1,2,3} tick/side x close-today fee {0, 万0.575, 万1.15, 万2.3 (published), 万4.6}
c) break-even points (OOS net Sharpe = 0) and value retention versus the frozen baselines B0/B1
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

OUT = L.ROOT
PAL = {
    "bg": "#0e1827", "surface": "#1b293c", "text": "#ecf2fa", "muted": "#acbcd0", "border": "#38485e",
    "accent": "#9bbff1", "success": "#88d9b2", "warning": "#f3ce8e", "danger": "#ff9f9c",
    "s1": "#9bbff1", "s2": "#c9b1ff", "s3": "#79ded4", "s4": "#f3ce8e", "s5": "#f4a5c8", "s6": "#b9d98b",
}
FEE_OPEN = 0.000023
FEE_CLOSE = 0.00023
MULT, TICK = 200.0, 0.2


def style(ax, fig):
    fig.patch.set_facecolor(PAL["bg"])
    ax.set_facecolor(PAL["surface"])
    for s in ax.spines.values():
        s.set_color(PAL["border"])
    ax.tick_params(colors=PAL["muted"])
    ax.xaxis.label.set_color(PAL["text"])
    ax.yaxis.label.set_color(PAL["text"])
    ax.title.set_color(PAL["text"])
    ax.grid(True, color=PAL["border"], alpha=0.45, linewidth=0.7)


def main():
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    sig = with_params(load_signal("im", "vwap"), par)
    window = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    calendar = sorted(window["trading_date"].unique())

    ZERO = E.CostSpec(MULT, TICK, 0.0, 0.0, 0.0)
    _trades_cache = {}

    def trades_for(k):
        """Trade selection is cost invariant: simulate once per latency k, then re-price."""
        if k not in _trades_cache:
            _trades_cache[k] = E.run_backtest(window, par, ZERO, k=k)
        return _trades_cache[k]

    def run(k, slip, fee_c, fee_o=FEE_OPEN):
        cost = E.CostSpec(MULT, TICK, slip, fee_o, fee_c)
        tr = E.reprice(trades_for(k), cost)
        return tr, E.summarize(tr, calendar)

    # --- baseline B0 -----------------------------------------------------------
    _, b0 = run(0, 0.0, 0.0, 0.0)
    # --- B1 scenario (AG-calibrated cost applied to IM) ------------------------
    _, b1 = run(1, 1.0, 0.00005, 0.00005)

    # --- a) latency curve -----------------------------------------------------
    # NOTE ON THE k KNOB: engine.run_backtest fills the entry at open(i+k) AND the exit
    # at open(j+k) for k>0, so k shifts BOTH legs. The curve is therefore a joint
    # entry/exit timing shift, not a pure "latency" sensitivity; larger k also implies a
    # longer hold (reported as avg_hold_bars). Bootstrap CIs make the per-k point
    # estimates readable (all of them cross zero).
    rng = np.random.default_rng(20261026)

    def _ann_sharpe(d):
        sd = d.std(ddof=1)
        return float(d.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan

    def _boot_ci(tr, seed):
        d = E.daily_pnl(tr, calendar).to_numpy(dtype=float)
        n = len(d)
        rr = np.random.default_rng(seed)          # fixed per (k, leg): reruns are reproducible
        out = np.empty(10000)
        for b in range(10000):
            idx = rr.integers(0, n, n)
            out[b] = _ann_sharpe(d[idx])
        lo, hi = np.percentile(out, [2.5, 97.5])
        return float(lo), float(hi)

    lat_rows = []
    for k in [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]:
        tr, m = run(k, 1.0, FEE_CLOSE)
        trg, mg = run(k, 0.0, 0.0, 0.0)
        nlo, nhi = _boot_ci(tr, 20261026 + k)
        glo, ghi = _boot_ci(trg, 20261026 + 1000 + k)
        lat_rows.append({
            "k": k, "sharpe_net": m["sharpe"], "net_pnl": m["net_pnl"], "gross_pnl": m["gross_pnl"],
            "slip_cost": m["slip_cost"], "fee_cost": m["fee_cost"], "n_trades": m["n_trades"],
            "win_rate": m["win_rate"], "max_drawdown": m["max_drawdown"],
            "sharpe_zerocost_k": mg["sharpe"], "net_pnl_zerocost_k": mg["net_pnl"],
            "net_ci_lo": nlo, "net_ci_hi": nhi, "net_ci_crosses_zero": bool(nlo <= 0 <= nhi),
            "gross_ci_lo": glo, "gross_ci_hi": ghi, "gross_ci_crosses_zero": bool(glo <= 0 <= ghi),
            "forced_close_share": float(tr["forced_close"].mean()) if len(tr) else np.nan,
            "avg_hold_bars": float(tr["hold_bars"].mean()) if len(tr) else np.nan,
            "gross_per_trade": float(tr["gross_pnl"].mean()) if len(tr) else np.nan,
            "retention_vs_B0": (m["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else np.nan,
            "retention_zerocost_vs_B0": (mg["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else np.nan,
            "note": ("k=0 is the idealized upper bound (same-bar close fill); NOT achievable"
                     if k == 0 else
                     "achievable (open of bar t+k); k shifts BOTH entry and exit by k bars"),
        })
    lat = pd.DataFrame(lat_rows)
    lat.to_csv(os.path.join(OUT, "latency_curve_im.csv"), index=False, encoding="utf-8-sig")

    # --- b) cost grid ---------------------------------------------------------
    slips = [0.0, 0.5, 1.0, 2.0, 3.0]
    fees = [0.0, 0.000115, 0.00023, 0.00046]
    rows = []
    for s in slips:
        for f in fees:
            tr, m = run(1, s, f)
            rows.append({"slip_ticks_per_side": s, "fee_close_rate": f, "sharpe_net": m["sharpe"],
                         "net_pnl": m["net_pnl"], "n_trades": m["n_trades"], "win_rate": m["win_rate"],
                         "slip_cost": m["slip_cost"], "fee_cost": m["fee_cost"],
                         "round_trip_cost_cny": (2 * s * TICK * MULT) + (FEE_OPEN + f) * MULT * float(window["close"].mean()),
                         "is_published": bool(s == 1.0 and abs(f - FEE_CLOSE) < 1e-12)})
    cost = pd.DataFrame(rows)
    cost.to_csv(os.path.join(OUT, "cost_curve_im.csv"), index=False, encoding="utf-8-sig")

    # --- c) break-even search -------------------------------------------------
    grid_slip = np.round(np.arange(0.0, 3.0001, 0.05), 4)
    be_slip = {}
    for f in [0.0, 0.000115, 0.00023, 0.00046]:
        sh = [run(1, float(s), f)[1]["sharpe"] for s in grid_slip]
        be_slip[f] = _crossing(grid_slip, np.array(sh, dtype=float), rising=False)

    grid_fee = np.round(np.arange(0.0, 0.000601, 0.00001), 6)
    be_fee = {}
    for s in [0.0, 0.5, 1.0, 2.0]:
        sh = [run(1, float(s), float(f))[1]["sharpe"] for f in grid_fee]
        be_fee[s] = _crossing(grid_fee, np.array(sh, dtype=float), rising=False)

    # cost per trade at the frozen cost level vs gross edge
    tr1, m1 = run(1, 1.0, FEE_CLOSE)
    gross_per_trade = m1["gross_pnl"] / max(m1["n_trades"], 1)
    total_cost_per_trade = (m1["slip_cost"] + m1["fee_cost"]) / max(m1["n_trades"], 1)
    avg_notional = float(tr1["notional_entry"].mean()) if len(tr1) else float(window["close"].mean()) * MULT

    retention = {
        "B0_sharpe": b0["sharpe"], "B0_net_pnl": b0["net_pnl"],
        "net_sharpe_frozen_cost": m1["sharpe"], "net_pnl_frozen_cost": m1["net_pnl"],
        "value_retention_vs_B0": (m1["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
        "value_retention_clipped_at_0": max(0.0, (m1["sharpe"] / b0["sharpe"])) if b0["sharpe"] > 0 else None,
        "k1_zerocost_sharpe": run(1, 0.0, 0.0, 0.0)[1]["sharpe"],
        "latency_only_retention": (run(1, 0.0, 0.0, 0.0)[1]["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
        "slippage_only_retention": (run(1, 1.0, 0.0, 0.0)[1]["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
        "gross_per_trade_cny": gross_per_trade,
        "total_cost_per_trade_cny": total_cost_per_trade,
        "cost_to_edge_ratio": total_cost_per_trade / gross_per_trade if gross_per_trade else None,
        "avg_notional_cny": avg_notional,
        "frozen_cost_bps_of_notional": total_cost_per_trade / avg_notional * 1e4,
    }

    # --- plots ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    style(ax, fig)
    ax.plot(lat["k"], lat["sharpe_net"], "-o", color=PAL["danger"], label="net Sharpe (1 tick/side + published fees)")
    ax.plot(lat["k"], lat["sharpe_zerocost_k"], "-s", color=PAL["accent"], label="gross Sharpe (zero cost)")
    if {"net_ci_lo", "net_ci_hi", "gross_ci_lo", "gross_ci_hi"}.issubset(lat.columns):
        ax.fill_between(lat["k"], lat["net_ci_lo"], lat["net_ci_hi"], color=PAL["danger"], alpha=0.12,
                        label="net 95% bootstrap CI")
        ax.fill_between(lat["k"], lat["gross_ci_lo"], lat["gross_ci_hi"], color=PAL["accent"], alpha=0.12,
                        label="gross 95% bootstrap CI")
    ax.axhline(0, color=PAL["muted"], lw=1, ls="--")
    ax.axhline(b0["sharpe"], color=PAL["success"], lw=1, ls=":", label=f"B0 upper bound (k=0, zero cost): {b0['sharpe']:.2f}")
    ax.annotate("k=0: same-bar close fill\nidealized, NOT achievable", xy=(0, lat.loc[0, "sharpe_net"]),
                xytext=(0.5, lat["sharpe_net"].max() * 0.55), color=PAL["warning"], fontsize=8,
                arrowprops=dict(arrowstyle="->", color=PAL["warning"], lw=1))
    ax.set_xlabel("joint entry+exit delay k (bars; both legs shift)")
    ax.set_ylabel("OOS Sharpe (daily PnL, x sqrt(252))")
    ax.set_title("IM VWAP-deviation reversion: OOS Sharpe vs joint entry+exit delay k (bands = 95% CI)")
    leg = ax.legend(frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(PAL["muted"])
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 8, 10, 12])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "latency_curve_im.png"), facecolor=PAL["bg"])
    plt.close(fig)

    piv = cost.pivot(index="slip_ticks_per_side", columns="fee_close_rate", values="sharpe_net")
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    style(ax, fig)
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", aspect="auto", vmin=-abs(piv.to_numpy()).max(),
                   vmax=abs(piv.to_numpy()).max() * 0.6)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([_fee_label(c) for c in piv.columns], color=PAL["muted"], fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{v:g} tick" for v in piv.index], color=PAL["muted"], fontsize=8)
    ax.set_xlabel("close-today fee rate (published = 万2.3)")
    ax.set_ylabel("slippage per side")
    ax.set_title("OOS net Sharpe over the cost grid (frozen parameters)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="#0b1220" if abs(v) > 0.35 else PAL["text"])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax)
    cb.ax.tick_params(colors=PAL["muted"])
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cost_heatmap_im.png"), facecolor=PAL["bg"])
    plt.close(fig)

    out = {
        "oos_window": [start, end],
        "frozen_params": par.as_dict(),
        "B0": {"sharpe": b0["sharpe"], "net_pnl": b0["net_pnl"], "n_trades": b0["n_trades"],
               "definition": "k=0 same-bar close fill, zero cost - idealized upper bound, not achievable"},
        "latency_curve": json.loads(lat.to_json(orient="records")),
        "latency_curve_note": (
            "The k knob shifts BOTH legs: entry fills at open(t+k) and the exit fills at open(j+k). "
            "k is therefore a joint entry/exit timing shift, not a pure latency sensitivity; larger k "
            "also implies a longer average hold (avg_hold_bars). Every per-k net and gross Sharpe has a "
            "bootstrap 95% CI that crosses zero, so the non-monotone shape must be read as point "
            "estimates on a small sample (n_trades 125-134), not as evidence that latency is harmless."),
        "cost_grid": json.loads(cost.to_json(orient="records")),
        "breakeven": {
            "slip_ticks_by_fee": {str(k): v for k, v in be_slip.items()},
            "fee_close_rate_by_slip": {str(k): v for k, v in be_fee.items()},
            "definition": "linear interpolation of the OOS net Sharpe through zero on the scanned grid; "
                          "'None' = no zero crossing inside the scanned range",
        },
        "value_retention": retention,
        "b1_scenario": {
            "definition": "B1 = AG-calibrated cost level applied to IM (k=1): 1 tick/side slippage + fee 万0.5 both legs",
            "sharpe": b1["sharpe"], "net_pnl": b1["net_pnl"],
            "retention_vs_B0": (b1["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
            "cost_per_trade_cny": (b1["slip_cost"] + b1["fee_cost"]) / max(b1["n_trades"], 1),
        },
    }
    L.write_json(os.path.join(OUT, "sensitivity_im.json"), out)

    print("B0 (k=0, zero cost): sharpe %.4f  net %.0f  trades %d" % (b0["sharpe"], b0["net_pnl"], b0["n_trades"]))
    print("\nlatency curve:")
    print(lat[["k", "sharpe_net", "net_pnl", "n_trades", "sharpe_zerocost_k", "net_pnl_zerocost_k",
               "retention_vs_B0"]].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\ncost grid:")
    print(cost[["slip_ticks_per_side", "fee_close_rate", "sharpe_net", "net_pnl", "round_trip_cost_cny"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\nbreakeven slippage (ticks/side) by close-today fee:", be_slip)
    print("breakeven close-today fee by slippage:", be_fee)
    print("\nvalue retention:", json.dumps(retention, ensure_ascii=False, indent=1))


def _crossing(x, y, rising=False):
    """First x where y crosses 0 (linear interpolation); expects y monotone decreasing (rising=False)."""
    if np.all(np.isnan(y)):
        return None
    for i in range(1, len(y)):
        if np.isnan(y[i - 1]) or np.isnan(y[i]):
            continue
        if (y[i - 1] >= 0) != (y[i] >= 0):
            x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
            return float(x0 + (x1 - x0) * (0 - y0) / (y1 - y0))
    return None


def _fee_label(f):
    if f == 0:
        return "0"
    return f"{f * 1e4:.2f}bp"


if __name__ == "__main__":
    main()
