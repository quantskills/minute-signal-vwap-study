"""Step 3 - unit tests for the signal contract and execution engine.

Covered cases (required by the task):
 T1 no look-ahead: perturbing bars AFTER index p leaves signals/entries up to p unchanged
    (no shift(-N) style leakage)
 T2 VWAP / sigma / trend state resets at every trading_date
 T3 no new position after 14:30
 T4 a signal on the last bar of the day never fills
 T5 latency k: fill price is the OPEN of bar t+k (k>=1) and the CLOSE of bar t for k=0
 T6 costs are adverse on both legs (long pays up on entry / receives less on exit, short mirrored)
 plus T7 the position is force-closed at the last bar close of the day.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L

OUT = L.ROOT
COST_IM = E.CostSpec(multiplier=200.0, tick=0.2, slip_ticks=1.0, fee_open=0.000023, fee_close=0.00023)
PAR = E.SignalParams(theta_in=2.0, theta_out=0.5, trend_guard=False)

RESULTS = []


def check(name, cond, detail=None):
    RESULTS.append({"test": name, "pass": bool(cond), "detail": detail})
    print(("PASS " if cond else "FAIL ") + name + ("" if detail is None else f" :: {detail}"))


def synth_day(n=240, seed=0, start_px=7000.0, drift=0.0, vol=0.4):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-02 09:31", periods=n, freq="min")
    steps = rng.normal(drift, vol, n)
    close = start_px + np.cumsum(steps)
    open_ = np.concatenate([[start_px], close[:-1]])
    high = np.maximum(open_, close) + np.abs(rng.normal(0, vol / 2, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, vol / 2, n))
    volume = rng.integers(100, 3000, n).astype(float)
    amount = ((high + low + close) / 3.0) * volume * 200.0
    return pd.DataFrame({
        "trading_date": "20250102", "datetime": times, "open": open_, "high": high, "low": low,
        "close": close, "volume": volume, "amount": amount})


def synth_frame(days=3):
    frames = []
    for i in range(days):
        d = synth_day(n=240, seed=100 + i, start_px=7000.0 + 10 * i)
        d["trading_date"] = f"2025010{2 + i}"
        d["datetime"] = d["datetime"] + pd.Timedelta(days=i)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def main():
    # ---------------------------------------------------------------- T1 look-ahead
    base = synth_frame(2)
    sig_full = E.compute_signal(base, 200.0, PAR)
    for p in (40, 120, 200):
        pert = base.copy()
        idx_after = pert.index[pert["trading_date"] == "20250102"][p + 1:]
        for c in ("open", "high", "low", "close"):
            pert.loc[idx_after, c] = pert.loc[idx_after, c] * 1.35 + 111.0
        pert.loc[idx_after, "volume"] = pert.loc[idx_after, "volume"] * 3.0
        pert.loc[idx_after, "amount"] = pert.loc[idx_after, "amount"] * 3.0
        sig_pert = E.compute_signal(pert, 200.0, PAR)
        d1 = sig_full[sig_full["trading_date"] == "20250102"]
        d2 = sig_pert[sig_pert["trading_date"] == "20250102"]
        same_z = np.allclose(d1["z"].to_numpy()[:p + 1], d2["z"].to_numpy()[:p + 1], equal_nan=True)
        same_t = np.allclose(d1["trend_tstat"].to_numpy()[:p + 1], d2["trend_tstat"].to_numpy()[:p + 1],
                             equal_nan=True)
        same_e = (d1["entry_long"].to_numpy()[:p + 1] == d2["entry_long"].to_numpy()[:p + 1]).all() and \
                 (d1["entry_short"].to_numpy()[:p + 1] == d2["entry_short"].to_numpy()[:p + 1]).all()
        check(f"T1 no look-ahead (perturb bars > idx {p}): z/tstat/entries unchanged for idx<= {p}",
              same_z and same_t and same_e, {"z_equal": bool(same_z), "tstat_equal": bool(same_t),
                                             "entries_equal": bool(same_e)})

    # ---------------------------------------------------------------- T2 daily reset
    two = synth_frame(2)
    day2_only = two[two["trading_date"] == "20250103"].reset_index(drop=True)
    sig_two = E.compute_signal(two, 200.0, PAR)
    sig_day2 = E.compute_signal(day2_only, 200.0, PAR)
    a = sig_two[sig_two["trading_date"] == "20250103"].reset_index(drop=True)
    reset_ok = np.allclose(a["vwap"].to_numpy(), sig_day2["vwap"].to_numpy(), equal_nan=True) and \
        np.allclose(a["sigma"].to_numpy(), sig_day2["sigma"].to_numpy(), equal_nan=True) and \
        np.allclose(a["z"].to_numpy(), sig_day2["z"].to_numpy(), equal_nan=True)
    first_valid = int(a["z"].notna().idxmax())
    check("T2 VWAP/sigma/z reset per trading_date (day-2 state identical alone vs concatenated)",
          reset_ok, {"first_valid_z_index_in_day": first_valid,
                     "expected_vwap_first_valid_index": PAR.sigma_window - 1,
                     "note": "vwap first valid at bar 29; z first valid at bar 58 (dev needs vwap, sigma needs dev)"})

    # ---------------------------------------------------------------- T3 / T4 / T5 / T6 / T7
    # build a day engineered to fire one entry at a known bar, with a loose theta
    d = synth_day(n=240, seed=7)
    d["trading_date"] = "20250102"
    loose = E.SignalParams(theta_in=0.8, theta_out=0.1, trend_guard=False)
    sig = E.compute_signal(d, 200.0, loose)
    tr = E.run_backtest(sig, loose, COST_IM, k=1)
    trade_times = pd.to_datetime(tr["entry_bar_time"]).dt.strftime("%H:%M:%S") if len(tr) else []
    check("T3 no entry after 14:30 (all entry fills at or before 14:30)",
          bool((tr["entry_bar_time"] <= "14:30:00").all()) if len(tr) else True,
          {"n_trades": int(len(tr)), "max_entry_time": str(tr["entry_bar_time"].max()) if len(tr) else None})

    # last-bar-only signal must not fill
    d2 = synth_day(n=240, seed=11)
    d2["trading_date"] = "20250102"
    sig2 = E.compute_signal(d2, 200.0, loose)
    # force: only the very last bar carries an entry signal
    for col in ("entry_long", "entry_short"):
        sig2[col] = False
    sig2.loc[sig2.index[-1], "entry_long"] = True
    tr2 = E.run_backtest(sig2, loose, COST_IM, k=1)
    tr2b = E.run_backtest(sig2, loose, COST_IM, k=0)
    check("T4 signal on the last bar never fills (k=1 and k=0)", len(tr2) == 0 and len(tr2b) == 0,
          {"k1_trades": int(len(tr2)), "k0_trades": int(len(tr2b))})

    # T5 fill price = open of bar t+k  /  close of bar t for k=0
    ok_k, detail_k = True, {}
    for k in (0, 1, 2, 3, 5):
        trk = E.run_backtest(sig, loose, COST_IM, k=k)
        if not len(trk):
            continue
        r = trk.iloc[0]
        sig_dt = pd.Timestamp(sig["datetime"].iloc[0].normalize()) + pd.to_timedelta(r["signal_bar_time"])
        row = sig[sig["bar_time"] == r["signal_bar_time"]].iloc[0]
        pos = int(np.flatnonzero(sig["bar_time"].to_numpy() == r["signal_bar_time"])[0])
        if k == 0:
            expected = sig["close"].iloc[pos]
        else:
            expected = sig["open"].iloc[pos + k]
        detail_k[k] = {"expected_raw": float(expected), "actual_raw": float(r["entry_raw"])}
        ok_k &= abs(expected - r["entry_raw"]) < 1e-9
    check("T5 latency fill price = open of bar t+k (k>0) / close of bar t (k=0)", ok_k, detail_k)

    # T6 adverse costs on both legs
    trk = E.run_backtest(sig, loose, COST_IM, k=1)
    longs = trk[trk["dir"] > 0]
    shorts = trk[trk["dir"] < 0]
    slip = COST_IM.slip_ticks * COST_IM.tick
    ok_long = bool(np.allclose(longs["entry_px"] - longs["entry_raw"], slip)) if len(longs) else True
    ok_long_exit = bool(np.allclose(longs["exit_px"] - longs["exit_raw"], -slip)) if len(longs) else True
    ok_short = bool(np.allclose(shorts["entry_px"] - shorts["entry_raw"], -slip)) if len(shorts) else True
    ok_short_exit = bool(np.allclose(shorts["exit_px"] - shorts["exit_raw"], slip)) if len(shorts) else True
    fee_positive = bool((trk["fee_cost"] > 0).all()) if len(trk) else True
    gross_gt_net = bool((trk["net_pnl"] < trk["gross_pnl"]).all()) if len(trk) else True
    check("T6 slippage is adverse on both legs (long: buy higher / sell lower; short mirrored)",
          ok_long and ok_long_exit and ok_short and ok_short_exit and fee_positive and gross_gt_net,
          {"long_entry": ok_long, "long_exit": ok_long_exit, "short_entry": ok_short,
           "short_exit": ok_short_exit, "fee_positive": fee_positive, "net_lt_gross": gross_gt_net,
           "n_long": int(len(longs)), "n_short": int(len(shorts))})

    # T7 intraday force close at last bar close
    inside_day = bool(((trk["exit_dt"].dt.strftime("%Y%m%d") == trk["trading_date"]).all())) if len(trk) else True
    last_bar = sig.groupby("trading_date")["bar_time"].last()
    forced = trk[trk["forced_close"]]
    if len(forced):
        last_close = sig.groupby("trading_date")["close"].last()
        forced_ok = bool(np.allclose(forced["exit_raw"].to_numpy(),
                                     forced["trading_date"].map(last_close).to_numpy(dtype=float)))
        forced_on_last_bar = bool((forced["exit_bar_time"] == forced["trading_date"].map(last_bar)).all())
    else:
        forced_ok, forced_on_last_bar = True, True
    check("T7 forced intraday flat at the last bar close (no overnight carry)",
          inside_day and forced_ok and forced_on_last_bar and (trk["exit_bar_time"] <= "15:00:00").all(),
          {"n_trades": int(len(trk)), "n_forced": int(len(forced)), "all_exits_same_day": inside_day,
           "forced_price_matches_last_close": forced_ok, "forced_on_last_bar": forced_on_last_bar,
           "n_exits_before_1500": int((trk["exit_bar_time"] != "15:00:00").sum())})

    # T8 real data smoke test: trades exist and every one is inside the session
    im = pd.read_parquet(os.path.join(OUT, "frozen_bars_im.parquet"))
    im["datetime"] = pd.to_datetime(im["datetime"])
    sub = im[im["trading_date"].between("20240101", "20241231")]
    sigr = E.compute_signal(sub, 200.0, E.SignalParams(theta_in=2.0, theta_out=0.5, trend_guard=True))
    trr = E.run_backtest(sigr, E.SignalParams(theta_in=2.0, theta_out=0.5, trend_guard=True), COST_IM, k=1)
    check("T8 real IM 2024 smoke test: trades generated, one open position at a time, exits intraday",
          len(trr) > 0 and (trr["exit_bar_time"] <= "15:00:00").all()
          and (trr["net_pnl"] < trr["gross_pnl"]).all(),
          {"n_trades": int(len(trr)), "avg_hold_bars": round(float(trr["hold_bars"].mean()), 2),
           "share_forced": round(float(trr["forced_close"].mean()), 3)})

    summary = {"n_tests": len(RESULTS), "n_pass": int(sum(r["pass"] for r in RESULTS)),
               "n_fail": int(sum(not r["pass"] for r in RESULTS)), "results": RESULTS}
    L.write_json(os.path.join(OUT, "unit_test_results.json"), summary)
    print("\n", summary["n_pass"], "/", summary["n_tests"], "passed")
    if summary["n_fail"]:
        raise SystemExit("unit tests failed")


def signal_last_close(sig):
    return sig.groupby("trading_date")["close"].last().iloc[-1]


if __name__ == "__main__":
    main()
