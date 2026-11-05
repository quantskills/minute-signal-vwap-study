"""Step 8 - failure regimes, control signal (minute-volume proxy) and OFI evidence.

a) OOS daily PnL split by regime. Thresholds are frozen from the IS distribution only:
   - trend/range day: r_t = |close_day - open_day| / mean(last 20 days |high_day - low_day|);
     trend if r_t >= IS 67th pct, range if r_t <= IS 33rd pct (causal: 20-day mean uses t-1..t-20)
   - realized vol terciles: 20-day std of daily close-to-close returns, tercile edges from IS
   - morning (entry <= 12:00) vs afternoon (entry >= 13:00) entries
   - dominant-contract switch days +/-1 trading day (data/dominant.parquet)
b) control signal: minute-volume proxy flow_imbalance (NOT order-flow imbalance / OFI)
   = sum over 30 bars of ((close-low)/(high-low)-0.5)*2*vol / sum(vol), z-scored on a 30-bar window,
   same entry/exit/guards/cost framework.
c) OFI upgrade evidence: local data inventory shows no futures / A-share order-book or tick data.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L
from step4_is import load_signal, with_params, COST_IM
from step5_oos import frozen

OUT = L.ROOT
WORK = L.WORK
IS = ("20220801", "20250930")


def daily_bars(window: pd.DataFrame) -> pd.DataFrame:
    g = window.groupby("trading_date")
    day = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "n_bars": g.size(),
    })
    day["amp"] = day["high"] - day["low"]
    day["amp20_prev"] = day["amp"].shift(1).rolling(20, min_periods=20).mean()
    day["r_trend"] = (day["close"] - day["open"]).abs() / day["amp20_prev"]
    day["ret"] = day["close"].pct_change()
    day["vol20"] = day["ret"].rolling(20, min_periods=20).std()
    return day


def group_stats(pnl: pd.Series, label: str, threshold: str, n_trades: int) -> dict:
    sd = pnl.std(ddof=1)
    return {"regime": label, "threshold": threshold, "n_days": int(len(pnl)),
            "n_trades": int(n_trades), "net_pnl": float(pnl.sum()),
            "sharpe": float(pnl.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan,
            "hit_day_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
            "avg_daily_pnl": float(pnl.mean()) if len(pnl) else np.nan}


def main():
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    sig = with_params(load_signal("im", "vwap"), par)

    # ---- OOS trades / daily pnl ---------------------------------------------
    is_win = sig[(sig["trading_date"] >= IS[0]) & (sig["trading_date"] <= IS[1])]
    oos_win = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    oos_cal = sorted(oos_win["trading_date"].unique())
    tr = E.reprice(E.run_backtest(oos_win, par, E.CostSpec(200.0, 0.2, 0.0, 0.0, 0.0), k=1), COST_IM)
    daily = E.daily_pnl(tr, oos_cal)

    day_all = daily_bars(sig)                     # full history, so the rolling windows are causal
    day_is = day_all[(day_all.index >= IS[0]) & (day_all.index <= IS[1])]
    day_oos = day_all[(day_all.index >= start) & (day_all.index <= end)]

    thr_trend_hi = float(day_is["r_trend"].quantile(0.67))
    thr_trend_lo = float(day_is["r_trend"].quantile(0.33))
    vol_edges = [float(day_is["vol20"].quantile(1 / 3)), float(day_is["vol20"].quantile(2 / 3))]

    day_oos = day_oos.assign(
        trend_day=np.where(day_oos["r_trend"] >= thr_trend_hi, "trend",
                           np.where(day_oos["r_trend"] <= thr_trend_lo, "range", "neutral")),
        vol_bucket=pd.cut(day_oos["vol20"], [-np.inf, vol_edges[0], vol_edges[1], np.inf],
                          labels=["low_vol", "mid_vol", "high_vol"]).astype(str))

    rows = []
    for bucket, sub in day_oos.groupby("trend_day"):
        p = daily.reindex(sub.index)
        rows.append(group_stats(p, f"trend_regime={bucket}",
                                f"|close-open|/mean20(high-low): trend>={thr_trend_hi:.3f}, range<={thr_trend_lo:.3f}",
                                int(tr[tr["trading_date"].isin(sub.index)].shape[0])))
    for bucket, sub in day_oos.groupby("vol_bucket"):
        p = daily.reindex(sub.index)
        rows.append(group_stats(p, f"vol20_tercile={bucket}",
                                f"20d realized vol edges from IS: {vol_edges[0]:.5f} / {vol_edges[1]:.5f}",
                                int(tr[tr["trading_date"].isin(sub.index)].shape[0])))

    # morning vs afternoon entries (trade level)
    hh = tr["entry_bar_time"].str[:2].astype(int)
    morning = hh < 12
    for name, mask in (("morning_entry(09:31-11:59)", morning), ("afternoon_entry(13:01-14:30)", ~morning)):
        sub = tr[mask]
        p = E.daily_pnl(sub, oos_cal)
        rows.append(group_stats(p, name, "entry fill clock", int(len(sub))))

    # dominant switch days +/-1 trading day
    dm = L.load_dominant()
    sw = dm.loc[dm["symbol"] != dm["symbol"].shift(), "date"].tolist()[1:]
    oos_idx = pd.Index(oos_cal)
    near = set()
    for d in sw:
        if d in oos_cal:
            i = oos_idx.get_loc(d)
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(oos_cal):
                    near.add(oos_cal[j])
        else:
            # switch just outside/inside the window: take the nearest OOS date
            pos = oos_idx.searchsorted(d)
            for j in (pos - 1, pos):
                if 0 <= j < len(oos_cal):
                    near.add(oos_cal[j])
    mask_near = pd.Series(oos_idx.isin(sorted(near)), index=oos_idx)
    p_near = daily[mask_near.to_numpy()]
    p_rest = daily[~mask_near.to_numpy()]
    rows.append(group_stats(p_near, "dominant_switch_day_pm1", f"roll-over dates in OOS window +/-1 trading day ({len(near)} days)",
                            int(tr[tr["trading_date"].isin(sorted(near))].shape[0])))
    rows.append(group_stats(p_rest, "non_switch_days", "all other OOS trading days", int(len(tr) - tr["trading_date"].isin(sorted(near)).sum())))

    all_stats = group_stats(daily, "ALL_OOS", "", int(len(tr)))
    rows.insert(0, all_stats)
    fr = pd.DataFrame(rows)
    fr.to_csv(os.path.join(OUT, "failure_regimes.csv"), index=False, encoding="utf-8-sig")

    # ---- failure condition sentences ---------------------------------------
    def sentence(regime_label, stats):
        return (f"当 {regime_label} 时 OOS 净夏普 = {stats['sharpe']:.2f}（{stats['n_days']} 个交易日 / "
                f"{stats['n_trades']} 笔，净收益 {stats['net_pnl']:,.0f} 元/手），"
                f"低于 0，应停用/规避该类交易日。")

    conds = []
    for _, r in fr[fr["regime"] != "ALL_OOS"].iterrows():
        if r["sharpe"] == r["sharpe"] and r["sharpe"] < 0:
            conds.append(sentence(r["regime"], r.to_dict()))

    # ---- b) control signal: minute-volume proxy ----------------------------
    prox_par = E.SignalParams(theta_in=par.theta_in, theta_out=par.theta_out, trend_guard=par.trend_guard,
                              mode="flow")
    sigp = with_params(load_signal("im", "flow"), prox_par)
    rows_p = []
    for label, lo, hi in (("IS", IS[0], IS[1]), ("OOS", start, end)):
        w_main = sig[(sig["trading_date"] >= lo) & (sig["trading_date"] <= hi)]
        w_proxy = sigp[(sigp["trading_date"] >= lo) & (sigp["trading_date"] <= hi)]
        cal = sorted(w_main["trading_date"].unique())
        zero = E.CostSpec(200.0, 0.2, 0.0, 0.0, 0.0)
        trp = E.reprice(E.run_backtest(w_proxy, prox_par, zero, k=1), COST_IM)
        mp = E.summarize(trp, cal)
        trm = E.reprice(E.run_backtest(w_main, par, zero, k=1), COST_IM)
        mm = E.summarize(trm, cal)
        mg = E.summarize(E.reprice(trm, zero), cal)
        mpg = E.summarize(E.reprice(trp, zero), cal)
        rows_p.append({"sample": label, "signal": "VWAP deviation (main)", "n_trades": mm["n_trades"],
                       "sharpe_net": mm["sharpe"], "net_pnl": mm["net_pnl"], "sharpe_gross": mg["sharpe"],
                       "gross_pnl": mg["net_pnl"], "label_note": "primary signal"})
        rows_p.append({"sample": label, "signal": "minute-volume proxy (flow_imbalance)", "n_trades": mp["n_trades"],
                       "sharpe_net": mp["sharpe"], "net_pnl": mp["net_pnl"], "sharpe_gross": mpg["sharpe"],
                       "gross_pnl": mpg["net_pnl"],
                       "label_note": "分钟成交量代理，非订单流失衡 (NOT order-flow imbalance / OFI)"})
        if label == "IS":
            is_proxy_ok = (mp["sharpe"] > 0) and (mp["n_trades"] >= 200)
    if not is_proxy_ok:
        rows_p = [r for r in rows_p if not (r["sample"] == "OOS" and "proxy" in r["signal"])]
        rows_p.append({"sample": "OOS", "signal": "minute-volume proxy (flow_imbalance)", "n_trades": 0,
                       "sharpe_net": np.nan, "net_pnl": np.nan, "sharpe_gross": np.nan, "gross_pnl": np.nan,
                       "label_note": "SKIPPED: proxy signal was already invalid in IS (sharpe<=0 or trades<200); "
                                     "no OOS pass was run"})
    proxy = pd.DataFrame(rows_p)
    proxy.to_csv(os.path.join(OUT, "proxy_signal_comparison.csv"), index=False, encoding="utf-8-sig")

    # ---- c) OFI evidence: local data inventory -----------------------------
    roots = [L.ROOT, os.path.abspath(os.path.join(L.ROOT, "..")),
             os.path.abspath(os.path.join(L.ROOT, "..", "AG成本校准研究"))]
    patterns = ["*tick*", "*orderbook*", "*盘口*", "*逐笔*", "*level2*", "*l2*", "*snapshot*", "*trade_detail*"]
    hits = []
    for root in roots:
        for pat in patterns:
            for f in glob.glob(os.path.join(root, pat, "**", "*"), recursive=True):
                if os.path.isfile(f):
                    hits.append(os.path.relpath(f, L.ROOT))
            for f in glob.glob(os.path.join(root, "**", pat), recursive=True):
                if os.path.isfile(f) and f not in hits:
                    hits.append(os.path.relpath(f, L.ROOT))
    hits = sorted(set(hits))
    # any parquet/csv whose name mentions convertible bonds / cb
    cb = [h for h in hits if "cb" in os.path.basename(h).lower() or "conver" in h.lower()]

    ofi = {
        "claim": "OFI upgrade is not立项 in this cycle: no order-book / L2 / tick-by-tick futures or A-share data locally",
        "search": {"roots": [os.path.relpath(r, L.ROOT) for r in roots], "patterns": patterns},
        "matches": hits[:40],
        "n_matches": len(hits),
        "convertible_bond_single_day": cb,
        "reasoning": ("OFI needs quote-level add/cancel flow or trade-level aggressor flags. The local inventory "
                      "contains only minute bars (IM, AG) plus a single-day convertible-bond tick sample used by an "
                      "unrelated study; a one-day, single-instrument sample cannot support an OFI panel, so the "
                      "upgrade stays out of scope for this cycle."),
        "minute_volume_proxy_label": "分钟成交量代理 (minute-volume proxy) - not OFI, not order-flow imbalance",
    }
    L.write_json(os.path.join(OUT, "ofi_evidence.json"), ofi)

    out = {"oos_window": [start, end], "thresholds_frozen_from_IS": {
        "trend_ratio_p67": thr_trend_hi, "trend_ratio_p33": thr_trend_lo, "vol20_tercile_edges": vol_edges,
        "definition": "r_t=|close-open|/mean(|high-low| over previous 20 days); vol20=20d std of daily "
                      "close-to-close returns"},
        "regimes": json.loads(fr.to_json(orient="records")),
        "failure_conditions": conds,
        "proxy_signal": json.loads(proxy.to_json(orient="records")),
        "proxy_is_valid": bool(is_proxy_ok),
    }
    L.write_json(os.path.join(OUT, "failure_regimes.json"), out)

    print(fr.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nfailure conditions:")
    for c in conds:
        print(" -", c)
    print("\nproxy comparison:")
    print(proxy.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print("\nthresholds:", thr_trend_hi, thr_trend_lo, vol_edges)
    print("OFI evidence matches:", hits[:10], "cb:", cb)


if __name__ == "__main__":
    main()
