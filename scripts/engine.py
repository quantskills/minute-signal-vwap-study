"""VWAP-deviation mean-reversion signal + intraday execution engine (LSY04-Q3).

Contract (README §3)
- VWAP over a rolling 30-bar window inside each trading_date, amount based:
  vwap_t = sum(amount[t-29..t]) / sum(volume[t-29..t]) / multiplier
  (fallback to typical-price VWAP if the dimension check fails).
- deviation z_t = (close_t - vwap_t) / std(close - vwap over the same 30 bars)
- entry  : z_t > +theta_in -> open short, z_t < -theta_in -> open long
- exit   : |z_t| <= theta_out
- trend guard (optional, causal): |OLS slope t-stat| of close over the last 30 bars > 3 -> no new entry
- late guard: no new position after 14:30 (signal bar clock AND fill bar clock must be <= 14:30)
- flat: every position is closed at the last bar close of its trading_date (no overnight)
- state resets at every trading_date (VWAP / sigma / trend state never cross days)
- execution: signal on bar t -> fill at bar t+k; k=0 means same-bar close (idealized upper bound,
  NOT achievable), k>=1 fills at the OPEN of bar t+k. Never fills on the last bar of the day.
- 1 lot fixed, symmetric long/short, no pyramiding.

Costs: slippage in ticks per side, adverse; exchange fee charged on notional (price*multiplier)
on both legs, close leg uses the same-day (平今) rate because the strategy is purely intraday.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

VWAP_WINDOW = 30
SIGMA_WINDOW = 30
TREND_WINDOW = 30
TREND_TSTAT_THR = 3.0
ENTRY_CUTOFF = "14:30:00"


@dataclass
class CostSpec:
    multiplier: float
    tick: float
    slip_ticks: float          # per side, adverse
    fee_open: float            # rate on notional (open leg)
    fee_close: float           # rate on notional (same-day close leg)

    def as_dict(self):
        d = asdict(self)
        d["slip_points"] = self.slip_ticks * self.tick
        d["slip_cny_per_side"] = self.slip_ticks * self.tick * self.multiplier
        d["round_trip_slip_cny"] = 2 * d["slip_cny_per_side"]
        return d


@dataclass
class SignalParams:
    theta_in: float = 2.0
    theta_out: float = 0.5
    trend_guard: bool = True
    trend_tstat_thr: float = TREND_TSTAT_THR
    vwap_window: int = VWAP_WINDOW
    sigma_window: int = SIGMA_WINDOW
    trend_window: int = TREND_WINDOW
    entry_cutoff: str = ENTRY_CUTOFF
    mode: str = "vwap"          # "vwap" | "flow" (minute-volume proxy)

    def as_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------- signal
def _day_tstat(close: np.ndarray, w: int = TREND_WINDOW) -> np.ndarray:
    """Causal OLS-slope t-stat of close on time inside each trading_date window."""
    n = len(close)
    out = np.full(n, np.nan)
    if n < w:
        return out
    win = np.lib.stride_tricks.sliding_window_view(close, w)      # (n-w+1, w)
    x = np.arange(w, dtype=float)
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    yc = win - win.mean(axis=1, keepdims=True)
    slope = (yc * xc).sum(axis=1) / sxx
    sse = (yc ** 2).sum(axis=1) - slope ** 2 * sxx
    sse = np.clip(sse, 0.0, None)
    dof = max(w - 2, 1)
    se = np.sqrt((sse / dof) / sxx)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, slope / se, 0.0)
    out[w - 1:] = t
    return out


def compute_signal(bars: pd.DataFrame, mult: float, params: SignalParams) -> pd.DataFrame:
    """Return a copy of `bars` with vwap/dev/sigma/z/tstat/entry flags.

    `bars` must be sorted by (trading_date, datetime) and contain trading_date,
    datetime, open/high/low/close/volume/amount.
    All state is computed strictly inside a trading_date group (`.rolling` default
    window is backward looking, i.e. only bars t and earlier).
    """
    w = params.vwap_window
    sw = params.sigma_window
    tw = params.trend_window
    out = bars.copy()
    out["bar_time"] = out["datetime"].dt.strftime("%H:%M:%S")

    z_all = np.full(len(out), np.nan)
    vw_all = np.full(len(out), np.nan)
    dev_all = np.full(len(out), np.nan)
    sig_all = np.full(len(out), np.nan)
    tst_all = np.full(len(out), np.nan)
    ratio_all = np.full(len(out), np.nan)

    for _, idx in out.groupby("trading_date", sort=False).indices.items():
        g = out.iloc[idx]
        close = g["close"].to_numpy(dtype=float)
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)
        vol = g["volume"].to_numpy(dtype=float)
        amt = g["amount"].to_numpy(dtype=float)
        typ = (high + low + close) / 3.0
        amt_adj = np.where(np.isnan(amt), typ * vol * mult, amt)

        s_vol = pd.Series(vol).rolling(w, min_periods=w).sum()
        s_amt = pd.Series(amt_adj).rolling(w, min_periods=w).sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            vwap = (s_amt / s_vol / mult).to_numpy(dtype=float)
        if params.mode == "vwap":
            dev = close - vwap
            sigma = pd.Series(dev).rolling(sw, min_periods=sw).std(ddof=0).to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(sigma > 0, dev / sigma, np.nan)
            tstat = _day_tstat(close, tw)
            ratio = np.full(len(close), np.nan)
        elif params.mode == "flow":
            # minute-volume proxy (NOT order-flow imbalance / OFI)
            span = high - low
            with np.errstate(divide="ignore", invalid="ignore"):
                relpos = np.where(span > 0, (close - low) / span, 0.5)
            fi = (relpos - 0.5) * 2.0 * vol
            num = pd.Series(fi).rolling(w, min_periods=w).sum()
            den = pd.Series(vol).rolling(w, min_periods=w).sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (num / den).to_numpy(dtype=float)
            r = pd.Series(ratio)
            rmean = r.rolling(sw, min_periods=sw).mean()
            rstd = r.rolling(sw, min_periods=sw).std(ddof=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = ((r - rmean) / rstd).to_numpy(dtype=float)
            z = np.where(np.asarray(rstd) > 0, z, np.nan)
            dev = np.full(len(close), np.nan)
            sigma = np.full(len(close), np.nan)
            tstat = _day_tstat(close, tw) if params.trend_guard else np.full(len(close), np.nan)
        else:
            raise ValueError(params.mode)

        z_all[idx] = z
        vw_all[idx] = vwap
        dev_all[idx] = dev
        sig_all[idx] = sigma
        tst_all[idx] = tstat
        ratio_all[idx] = ratio

    out["vwap"] = vw_all
    out["dev"] = dev_all
    out["sigma"] = sig_all
    out["z"] = z_all
    out["trend_tstat"] = tst_all
    out["flow_ratio"] = ratio_all
    out["trend_block"] = (np.abs(tst_all) > params.trend_tstat_thr) if params.trend_guard else False
    out["entry_long"] = (out["z"] < -params.theta_in).fillna(False)
    out["entry_short"] = (out["z"] > params.theta_in).fillna(False)
    out["exit_sig"] = (out["z"].abs() <= params.theta_out).fillna(False)
    return out


# ----------------------------------------------------------------------------- backtest
def run_backtest(sig: pd.DataFrame, params: SignalParams, cost: CostSpec, k: int = 1) -> pd.DataFrame:
    """Simulate one lot, fixed size, at most one position at a time, flat by the close."""
    mult = cost.multiplier
    slip_pts = cost.slip_ticks * cost.tick
    cutoff = params.entry_cutoff
    records = []

    for td, idx in sig.groupby("trading_date", sort=False).indices.items():
        g = sig.iloc[idx]
        n = len(g)
        if n < 2:
            continue
        op = g["open"].to_numpy(dtype=float)
        cl = g["close"].to_numpy(dtype=float)
        bt = g["bar_time"].to_numpy()
        el = g["entry_long"].to_numpy(dtype=bool)
        es = g["entry_short"].to_numpy(dtype=bool)
        tb = g["trend_block"].to_numpy(dtype=bool)
        xs = g["exit_sig"].to_numpy(dtype=bool)
        z = g["z"].to_numpy(dtype=float)
        dts = g["datetime"].to_numpy()

        cand = (el | es) & (~tb)
        last = n - 1
        i = 0
        while i <= last:
            nxt = np.flatnonzero(cand[i:])
            if nxt.size == 0:
                break
            i = int(i + nxt[0])
            # guards
            if bt[i] >= cutoff:            # signal formed after 14:30 -> no new position
                i += 1
                continue
            if i >= last:                  # never trade on the last bar of the day
                i += 1
                continue
            f = i + k if k > 0 else i
            if f > last or (k > 0 and bt[f] > cutoff):
                i += 1
                continue
            d = 1.0 if el[i] else -1.0
            entry_raw = op[f] if k > 0 else cl[i]
            entry_px = entry_raw + d * slip_pts
            # find exit
            exit_idx = None
            g_fill = None
            j0 = f if k > 0 else f + 1
            for j in range(j0, n):
                if xs[j]:
                    gj = j + k if k > 0 else j
                    if gj <= last and gj > f:
                        exit_idx, g_fill = j, gj
                        break
            if exit_idx is None:
                g_fill = last
                exit_raw = cl[last]
                forced = True
            else:
                exit_raw = op[g_fill] if k > 0 else cl[g_fill]
                forced = False
            exit_px = exit_raw - d * slip_pts
            gross = d * (exit_raw - entry_raw) * mult
            slip_cost = 2.0 * slip_pts * mult
            fee_cost = cost.fee_open * entry_raw * mult + cost.fee_close * exit_raw * mult
            net = gross - slip_cost - fee_cost
            records.append({
                "trading_date": td,
                "dir": int(d),
                "entry_dt": dts[f] if k > 0 else dts[i],
                "entry_bar_time": bt[f] if k > 0 else bt[i],
                "signal_bar_time": bt[i],
                "exit_dt": dts[g_fill],
                "exit_bar_time": bt[g_fill],
                "entry_signal_idx_offset": int(f - i),
                "entry_raw": float(entry_raw), "entry_px": float(entry_px),
                "exit_raw": float(exit_raw), "exit_px": float(exit_px),
                "forced_close": bool(forced),
                "hold_bars": int(g_fill - f),
                "entry_z": float(z[i]),
                "gross_pnl": float(gross), "slip_cost": float(slip_cost),
                "fee_cost": float(fee_cost), "net_pnl": float(net),
                "notional_entry": float(entry_raw * mult),
            })
            i = max(g_fill, i + 1)

    cols = ["trading_date", "dir", "entry_dt", "entry_bar_time", "signal_bar_time", "exit_dt",
            "exit_bar_time", "entry_signal_idx_offset", "entry_raw", "entry_px", "exit_raw", "exit_px",
            "forced_close", "hold_bars", "entry_z", "gross_pnl", "slip_cost", "fee_cost", "net_pnl",
            "notional_entry"]
    return pd.DataFrame(records, columns=cols)


def reprice(trades: pd.DataFrame, cost: CostSpec) -> pd.DataFrame:
    """Re-cost an existing trade list.

    Trade selection in this contract does not depend on costs (no PnL stops), so the
    entry/exit bars are invariant: only the PnL decomposition changes. This keeps the
    cost/latency grids cheap and guarantees the grids are apples-to-apples.
    """
    if not len(trades):
        return trades.copy()
    out = trades.copy()
    mult = cost.multiplier
    slip_pts = cost.slip_ticks * cost.tick
    d = out["dir"].to_numpy(dtype=float)
    out["entry_px"] = out["entry_raw"] + d * slip_pts
    out["exit_px"] = out["exit_raw"] - d * slip_pts
    out["gross_pnl"] = d * (out["exit_raw"] - out["entry_raw"]) * mult
    out["slip_cost"] = 2.0 * slip_pts * mult
    out["fee_cost"] = cost.fee_open * out["entry_raw"] * mult + cost.fee_close * out["exit_raw"] * mult
    out["net_pnl"] = out["gross_pnl"] - out["slip_cost"] - out["fee_cost"]
    out["notional_entry"] = out["entry_raw"] * mult
    return out


def daily_pnl(trades: pd.DataFrame, calendar: list[str]) -> pd.Series:
    if len(trades):
        s = trades.groupby("trading_date")["net_pnl"].sum()
    else:
        s = pd.Series(dtype=float)
    return s.reindex(pd.Index(calendar, name="trading_date"), fill_value=0.0).astype(float)


def max_drawdown(pnl: pd.Series) -> float:
    if not len(pnl):
        return 0.0
    eq = pnl.cumsum()
    peak = eq.cummax()
    return float((eq - peak).min())


def summarize(trades: pd.DataFrame, calendar: list[str], label: str = "") -> dict:
    d = daily_pnl(trades, calendar)
    n = len(trades)
    sd = d.std(ddof=1) if len(d) > 2 else np.nan
    sharpe = float(d.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan
    gross = float(trades["gross_pnl"].sum()) if n else 0.0
    net = float(trades["net_pnl"].sum()) if n else 0.0
    win = float((trades["net_pnl"] > 0).mean()) if n else np.nan
    return {
        "label": label,
        "n_trades": int(n),
        "n_days": int(len(d)),
        "net_pnl": net,
        "gross_pnl": gross,
        "slip_cost": float(trades["slip_cost"].sum()) if n else 0.0,
        "fee_cost": float(trades["fee_cost"].sum()) if n else 0.0,
        "sharpe": sharpe,
        "sharpe_gross": _sharpe_from_gross(trades, calendar),
        "ann_net_pnl": float(d.mean() * 252),
        "max_drawdown": max_drawdown(d),
        "win_rate": win,
        "avg_net_per_trade": float(net / n) if n else np.nan,
        "avg_hold_bars": float(trades["hold_bars"].mean()) if n else np.nan,
        "forced_close_share": float(trades["forced_close"].mean()) if n else np.nan,
        "n_long": int((trades["dir"] > 0).sum()) if n else 0,
        "n_short": int((trades["dir"] < 0).sum()) if n else 0,
        "gross_per_trade": float(gross / n) if n else np.nan,
        "net_per_trade_bps_of_notional": float((net / n) / trades["notional_entry"].mean() * 1e4) if n else np.nan,
        "daily_std": float(sd) if sd == sd else np.nan,
    }


def _sharpe_from_gross(trades: pd.DataFrame, calendar: list[str]) -> float:
    if not len(trades):
        return np.nan
    s = trades.groupby("trading_date")["gross_pnl"].sum().reindex(
        pd.Index(calendar, name="trading_date"), fill_value=0.0).astype(float)
    sd = s.std(ddof=1)
    return float(s.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan


def run_pipeline(sig: pd.DataFrame, params: SignalParams, cost: CostSpec, k: int,
                 start: str, end: str, label: str = "") -> tuple[pd.DataFrame, dict]:
    window = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    trades = run_backtest(window, params, cost, k=k)
    calendar = sorted(window["trading_date"].unique())
    return trades, summarize(trades, calendar, label=label)
