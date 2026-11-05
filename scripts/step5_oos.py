"""Step 5 - OOS single pass with the frozen parameters (no tuning inside OOS)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L
from step4_is import COST_IM, load_signal, with_params, OOS_END

OUT = L.ROOT


def frozen():
    man = json.load(open(os.path.join(OUT, "run_manifest.json"), encoding="utf-8"))
    p = man["frozen_params"]
    par = E.SignalParams(theta_in=p["theta_in"], theta_out=p["theta_out"], trend_guard=p["trend_guard"],
                         trend_tstat_thr=p["trend_tstat_thr"], vwap_window=p["vwap_window"],
                         sigma_window=p["sigma_window"], trend_window=p["trend_window"],
                         entry_cutoff=p["entry_cutoff"], mode="vwap")
    sp = man["sample_split"]
    return man, par, sp


def main():
    man, par, sp = frozen()
    oos_start = sp["OOS"][0]
    oos_end = sp["OOS"][1]

    sig = load_signal("im", "vwap")
    s = with_params(sig, par)

    trades, m = E.run_pipeline(s, par, COST_IM, k=1, start=oos_start, end=oos_end, label="OOS_frozen_k1")
    window = s[(s["trading_date"] >= oos_start) & (s["trading_date"] <= oos_end)]
    calendar = sorted(window["trading_date"].unique())
    d = E.daily_pnl(trades, calendar)

    # reference points on the same window (defined on IS, not tuned in OOS)
    trades_b0, m_b0 = E.run_pipeline(
        s, par, E.CostSpec(200.0, 0.2, 0.0, 0.0, 0.0), k=0, start=oos_start, end=oos_end, label="B0_k0_zerocost")
    trades_g, m_gross = E.run_pipeline(
        s, par, E.CostSpec(200.0, 0.2, 0.0, 0.0, 0.0), k=1, start=oos_start, end=oos_end, label="k1_zerocost")

    monthly = trades.groupby(trades["trading_date"].str[:6]).agg(
        net_pnl=("net_pnl", "sum"), gross_pnl=("gross_pnl", "sum"),
        slip_cost=("slip_cost", "sum"), fee_cost=("fee_cost", "sum"),
        n_trades=("net_pnl", "size"), win_rate=("net_pnl", lambda x: float((x > 0).mean()))).reset_index()
    monthly["month"] = monthly["trading_date"]
    # monthly sharpe from daily pnl inside the month
    rows = []
    for _, r in monthly.iterrows():
        dd = d[d.index.str[:6] == r["month"]]
        sd = dd.std(ddof=1)
        rows.append({"sharpe": float(dd.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan,
                     "max_drawdown": E.max_drawdown(dd)})
    monthly = pd.concat([monthly, pd.DataFrame(rows)], axis=1)

    recs = []
    for k, v in m.items():
        recs.append({"section": "oos_summary", "item": k, "net_pnl": m["net_pnl"], "n_trades": m["n_trades"],
                     "win_rate": m["win_rate"], "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
                     "note": "frozen params, k=1, 1 tick/side + published fees"})
        break
    recs.append({"section": "reference", "item": "B0_k0_zerocost", "net_pnl": m_b0["net_pnl"],
                 "n_trades": m_b0["n_trades"], "win_rate": m_b0["win_rate"], "sharpe": m_b0["sharpe"],
                 "max_drawdown": m_b0["max_drawdown"],
                 "note": "idealized upper bound: same-bar close fill (k=0) with zero costs - NOT achievable"})
    recs.append({"section": "reference", "item": "k1_zerocost", "net_pnl": m_gross["net_pnl"],
                 "n_trades": m_gross["n_trades"], "win_rate": m_gross["win_rate"], "sharpe": m_gross["sharpe"],
                 "max_drawdown": m_gross["max_drawdown"], "note": "gross edge with realistic k=1 execution"})
    for _, r in monthly.iterrows():
        recs.append({"section": "monthly", "item": r["month"], "net_pnl": r["net_pnl"], "n_trades": r["n_trades"],
                     "win_rate": r["win_rate"], "sharpe": r["sharpe"], "max_drawdown": r["max_drawdown"],
                     "note": f"gross {r['gross_pnl']:.0f} / slip {r['slip_cost']:.0f} / fee {r['fee_cost']:.0f}"})
    out = pd.DataFrame(recs)
    out.to_csv(os.path.join(OUT, "oos_summary.csv"), index=False, encoding="utf-8-sig")

    d.rename("net_pnl").reset_index().assign(cum=lambda x: x["net_pnl"].cumsum()).to_csv(
        os.path.join(OUT, "oos_daily_pnl.csv"), index=False, encoding="utf-8-sig")
    trades.to_csv(os.path.join(OUT, "oos_trades.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "oos_window": [oos_start, oos_end],
        "embargo_window": sp["embargo_window"],
        "frozen_params": par.as_dict(),
        "n_oos_days": int(len(calendar)),
        "oos": m,
        "B0_k0_zerocost": m_b0,
        "k1_zerocost": m_gross,
        "value_retention_vs_B0": (m["sharpe"] / m_b0["sharpe"]) if m_b0["sharpe"] and m_b0["sharpe"] > 0 else None,
        "monthly": json.loads(monthly[["month", "net_pnl", "n_trades", "sharpe", "win_rate"]].to_json(orient="records")),
    }
    L.write_json(os.path.join(OUT, "oos_summary.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("monthly",)}, ensure_ascii=False, indent=1)[:2600])
    print("\nmonthly:")
    print(monthly[["month", "net_pnl", "gross_pnl", "slip_cost", "fee_cost", "n_trades", "win_rate", "sharpe"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
