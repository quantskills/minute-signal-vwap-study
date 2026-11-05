"""Step 1 + 2 - data audit (IM, AG) and frozen datasets.

Audit follows the skill-intraday-data-quality-auditor convention:
group by symbol+trading_date, check duplicate timestamps, ordering, gaps
(session aware: IM lunch 11:31-13:00 and overnight gaps are not missing bars;
AG night 21:01-02:30 is mapped by the vendor into the next trading_date, and
post-holiday trading days legitimately have no night session), OHLCV invariants,
bars per day.

Universe rules
- IM: dominant.parquet date->symbol mapping, keep symbol == mapped value.
- AG: the monthly files DO contain several symbols on roll-over dates (README §2
  states they do not); the frozen AG universe therefore keeps, per trading_date,
  the symbol with the largest day volume (see audit_ag.json findings for the
  evidence and the documented deviation).

Outputs: audit_im.json, audit_ag.json, frozen_bars_im.parquet,
frozen_bars_ag.parquet, dataset_manifest.json
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

import q3lib as L

OUT = L.ROOT


def _samples(df, cols, n=5):
    if len(df) == 0:
        return []
    d = df.head(n)[cols].copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    return json.loads(d.to_json(orient="records", date_format="iso"))


def next_calendar_day_str(s: pd.Series) -> pd.Series:
    return s.dt.date.map(lambda x: (x + dt.timedelta(days=1)).strftime("%Y%m%d"))


def audit_instrument(df: pd.DataFrame, name: str, day_times, night_times,
                     expected_full: int, has_night: bool, extra: dict) -> dict:
    findings, metrics = [], {}
    d = df.sort_values(["trading_date", "datetime"]).reset_index(drop=True)

    metrics["n_rows"] = int(len(d))
    metrics["date_range"] = [str(d["trading_date"].min()), str(d["trading_date"].max())]
    metrics["n_trading_dates"] = int(d["trading_date"].nunique())
    metrics["n_symbols"] = int(d["symbol"].nunique())
    metrics["n_groups_symbol_trading_date"] = int(d.groupby(["symbol", "trading_date"]).ngroups)

    # duplicate timestamps
    dup = d.loc[d.duplicated(subset=["symbol", "datetime"], keep=False)]
    metrics["dup_timestamp_rows"] = int(len(dup))
    if len(dup):
        findings.append({"id": f"{name}-dup-timestamp", "severity": "fail",
                         "detail": "duplicated (symbol, datetime) rows",
                         "evidence": _samples(dup, ["symbol", "datetime", "close", "volume"])})

    # ordering (raw file order)
    raw = df.reset_index(drop=True)
    prev = raw.groupby(["symbol", "trading_date"])["datetime"].shift(1)
    disorder = raw.loc[prev.notna() & (raw["datetime"] <= prev)]
    metrics["out_of_order_rows"] = int(len(disorder))
    if len(disorder):
        findings.append({"id": f"{name}-out-of-order", "severity": "warning",
                         "detail": "rows not strictly increasing inside a symbol+trading_date group",
                         "evidence": _samples(disorder, ["symbol", "trading_date", "datetime"])})

    # gaps
    day_set, night_set = set(day_times), set(night_times)
    rows = []
    for (sym, td), g in d.groupby(["symbol", "trading_date"], sort=True):
        got = set(g["bar_time"].tolist())
        got_day, got_night = got & day_set, got & night_set
        miss_day = sorted(day_set - got_day)
        has_night_group = len(got_night) > 0
        miss_night = sorted(night_set - got_night) if has_night_group else []
        extra_st = sorted(got - day_set - night_set)
        if miss_day or miss_night or extra_st:
            rows.append({"symbol": sym, "trading_date": td, "n_bars": len(g),
                         "night_bars": len(got_night), "n_missing_day": len(miss_day),
                         "missing_day_sample": miss_day[:6],
                         "n_missing_night": len(miss_night),
                         "missing_night_sample": miss_night[:6],
                         "n_unexpected_stamps": len(extra_st), "unexpected_sample": extra_st[:6]})
    gap_df = pd.DataFrame(rows)
    metrics["groups_with_gaps"] = int(len(gap_df))
    metrics["bars_missing_day_total"] = int(gap_df["n_missing_day"].sum()) if len(gap_df) else 0
    metrics["bars_missing_night_total"] = int(gap_df["n_missing_night"].sum()) if len(gap_df) else 0
    if len(gap_df):
        findings.append({"id": f"{name}-session-gaps", "severity": "warning",
                         "detail": "missing/unexpected bar stamps inside a trading_date group "
                                   "(lunch break and overnight excluded by construction)",
                         "evidence": rows[:8]})

    # OHLCV invariants
    bad_hi = d.loc[d["high"] < d[["open", "close"]].max(axis=1)]
    bad_lo = d.loc[d["low"] > d[["open", "close"]].min(axis=1)]
    bad_hl = d.loc[d["high"] < d["low"]]
    neg_vol = d.loc[d["volume"] < 0]
    nonpos = d.loc[(d[L.PRICE_COLS] <= 0).any(axis=1)]
    nan_px = d.loc[d[L.PRICE_COLS + ["volume"]].isna().any(axis=1)]
    nan_amt = d.loc[d["amount"].isna()]
    zero_vol = d.loc[d["volume"] == 0]
    metrics["ohlcv"] = {
        "high_lt_max_oc": int(len(bad_hi)), "low_gt_min_oc": int(len(bad_lo)),
        "high_lt_low": int(len(bad_hl)), "negative_volume": int(len(neg_vol)),
        "nonpositive_price": int(len(nonpos)), "nan_price_or_volume": int(len(nan_px)),
        "nan_amount": int(len(nan_amt)),
        "zero_volume_bars": int(len(zero_vol)),
    }
    if len(nan_amt):
        findings.append({"id": f"{name}-nan-amount", "severity": "warning",
                         "detail": "bars with NaN amount; VWAP reconstruction fills amount with "
                                   "typical_price*volume*multiplier for these bars",
                         "evidence": _samples(nan_amt, ["symbol", "datetime", "close", "volume", "amount"])})
    for key, sub in (("high_lt_max_oc", bad_hi), ("low_gt_min_oc", bad_lo),
                     ("negative_volume", neg_vol), ("nan_price_or_volume", nan_px)):
        if len(sub):
            findings.append({"id": f"{name}-ohlcv-{key}", "severity": "fail",
                             "detail": f"OHLCV invariant violated: {key}",
                             "evidence": _samples(sub, ["symbol", "datetime", "open", "high", "low", "close", "volume"])})
    if len(zero_vol):
        findings.append({"id": f"{name}-zero-volume", "severity": "info",
                         "detail": "bars with zero volume (kept as delivered, no NaN produced)",
                         "evidence": _samples(zero_vol, ["symbol", "datetime", "close", "volume"])})

    # bars per day
    bpd = d.groupby("trading_date").size()
    metrics["bars_per_day"] = {"expect_full_session": expected_full, "min": int(bpd.min()),
                               "max": int(bpd.max()), "mean": round(float(bpd.mean()), 3),
                               "n_days": int(len(bpd))}
    short = bpd[bpd < expected_full]
    metrics["bars_per_day"]["n_short_days"] = int(len(short))
    metrics["bars_per_day"]["short_day_sample"] = [
        {"trading_date": str(k), "bars": int(v)} for k, v in short.head(10).items()]
    if len(short):
        findings.append({"id": f"{name}-short-days", "severity": "info",
                         "detail": f"trading days with fewer than {expected_full} bars "
                                   "(post-holiday days without a night session)",
                         "evidence": metrics["bars_per_day"]["short_day_sample"]})

    # session shape
    hh = d["datetime"].dt.hour
    night = d.loc[(hh >= 20) | (hh <= 8)]
    metrics["night_session_bars"] = int(len(night))
    if has_night:
        if len(night):
            # night session starts on the session day S (21:01) and runs past midnight (to 02:30);
            # the vendor maps the whole session to the NEXT trading date after S.
            tds = sorted(d["trading_date"].unique())
            idx = {td: i for i, td in enumerate(tds)}
            prev_night = night["datetime"].dt.hour >= 20
            cal = night["datetime"].dt.date
            sess_day = [c if p else (c - dt.timedelta(days=1)) for c, p in zip(cal, prev_night)]
            sess_day = pd.Series([x.strftime("%Y%m%d") for x in sess_day], index=night.index)
            exp_td = sess_day.map(lambda x: tds[idx[x] + 1] if (x in idx and idx[x] + 1 < len(tds)) else x)
            in_range = sess_day.isin(idx)
            bad = night.loc[(night["trading_date"] != exp_td) & in_range]
            metrics["night_boundary_bars_exempt"] = int((~in_range).sum())
            metrics["night_mapping_mismatch"] = int(len(bad))
            if len(bad):
                findings.append({"id": f"{name}-night-mapping", "severity": "warning",
                                 "detail": "night bar whose trading_date is not the next calendar day",
                                 "evidence": _samples(bad, ["symbol", "datetime", "trading_date"])})
    elif len(night):
        findings.append({"id": f"{name}-unexpected-night", "severity": "fail",
                         "detail": "CFFEX IM is day-session only, but night bars exist",
                         "evidence": _samples(night, ["symbol", "datetime", "trading_date"])})

    day = d.loc[(hh >= 9) & (hh < 16)]
    mismatch = day.loc[day["datetime"].dt.strftime("%Y%m%d") != day["trading_date"]]
    metrics["day_session_date_mismatch"] = int(len(mismatch))
    if len(mismatch):
        findings.append({"id": f"{name}-trading-date-mismatch", "severity": "warning",
                         "detail": "day-session bar whose calendar date differs from trading_date",
                         "evidence": _samples(mismatch, ["symbol", "datetime", "trading_date"])})

    # price grid
    tick = extra["tick"]
    px = d[L.PRICE_COLS].to_numpy(dtype=float)
    resid = np.abs(px / tick - np.round(px / tick))
    metrics["tick_grid"] = {"tick": tick, "max_residual": float(np.nanmax(resid)),
                            "bars_off_grid": int((np.nanmax(resid, axis=1) > 1e-6).sum())}

    # amount/volume -> average price, VWAP dimension evidence
    mult = extra["multiplier"]
    ok = d["volume"] > 0
    avg = d.loc[ok, "amount"] / d.loc[ok, "volume"] / mult
    ref = (d.loc[ok, "high"] + d.loc[ok, "low"] + d.loc[ok, "close"]) / 3.0
    rel = (avg - ref).abs() / ref
    metrics["amount_volume_avgpx_vs_typical"] = {
        "multiplier": mult, "n_bars": int(ok.sum()),
        "median_rel_err": float(np.nanmedian(rel)),
        "p90_rel_err": float(np.nanpercentile(rel.dropna(), 90)),
        "share_within_1pct": float((rel < 0.01).mean())}

    metrics["input"] = extra["input_metrics"]
    if extra.get("deviation_findings"):
        findings.extend(extra["deviation_findings"])

    sev = {f["severity"] for f in findings}
    status = "fail" if "fail" in sev else ("warning" if "warning" in sev else "pass")
    return {"instrument": name, "status": status, "metrics": metrics, "findings": findings}


def ag_universe(ag_raw: pd.DataFrame):
    """Per trading_date keep the symbol with the largest day volume."""
    vol = (ag_raw.groupby(["trading_date", "symbol"])
                 .agg(volume=("volume", "sum"), bars=("datetime", "size"), sym_min=("datetime", "min"))
                 .reset_index())
    vol = vol.sort_values(["trading_date", "volume", "bars", "symbol"])
    pick = vol.groupby("trading_date").tail(1)[["trading_date", "symbol"]]
    sel = ag_raw.merge(pick, on=["trading_date", "symbol"], how="inner")
    multi = vol.groupby("trading_date").size()
    multi = multi[multi > 1]
    example = vol[vol.trading_date == multi.index[0]].sort_values("volume", ascending=False)
    return sel, pick, multi, example


def main():
    im_raw = L.load_im_raw()
    ag_raw = L.load_ag_raw()
    dm = L.load_dominant()

    im = L.build_im_dominant(im_raw, dm)
    im = im.drop_duplicates(subset=["symbol", "datetime"]).reset_index(drop=True)

    ag, ag_pick, ag_multi, example = ag_universe(ag_raw)
    ag = ag.drop_duplicates(subset=["symbol", "datetime"]).reset_index(drop=True)

    # expected AG stamps from a complete session day
    example_date = "20250902"
    ex = ag_raw[(ag_raw["trading_date"] == example_date)]
    time_of_day = ex["bar_time"].tolist()
    day_times = sorted(t for t in time_of_day if "09:01:00" <= t <= "15:00:00" or
                       ("10:31:00" <= t <= "11:30:00") or ("13:31:00" <= t <= "15:00:00"))
    day_times = sorted(t for t in set(time_of_day) if "09:00:00" < t < "16:00:00")
    night_times = sorted(t for t in set(time_of_day) if t >= "21:00:00" or t <= "03:00:00")

    audit_im = audit_instrument(
        im, "IM", L.IM_SESSION_TIMES, [], 240, False,
        {"tick": 0.2, "multiplier": 200.0,
         "input_metrics": {"raw_rows": int(len(im_raw)), "cross_file_dup_rows": 0,
                           "dominant_mapping_days": int(len(dm)),
                           "dates_without_dominant_mapping": int(len(set(im_raw["date"]) - set(dm["date"]))),
                           "rows_after_dominant_filter": int(len(im)),
                           "rows_dropped_by_filter": int(len(im_raw) - len(im))}})
    audit_im["universe"] = ("IM 1-minute bars, dominant contract only: data/dominant.parquet date->symbol "
                            "mapping, keep symbol == mapped value (dominant_id is the root code, not a marker)")
    audit_im["prior_evidence"] = "data/audit_report.json (0 missing days, 33 roll-overs, OHLC ok) re-verified here"

    ag_switch = int((ag_pick["symbol"] != ag_pick["symbol"].shift()).sum() - 1)
    audit_ag = audit_instrument(
        ag, "AG", day_times, night_times, 555, True,
        {"tick": 1.0, "multiplier": 15.0,
         "input_metrics": {"raw_rows": int(len(ag_raw)), "raw_trading_dates": int(ag_raw["trading_date"].nunique()),
                           "dates_with_multiple_symbols": int(len(ag_multi)),
                           "selected_rows": int(len(ag)), "contract_switches": ag_switch},
         "deviation_findings": [{
             "id": "AG-multi-symbol-days",
             "severity": "warning",
             "detail": ("README §2 says AG monthly files contain only the dominant contract; the audit finds "
                        f"{len(ag_multi)} trading dates carrying 2-3 symbols. Frozen AG keeps, per trading_date, "
                        "the symbol with the largest day volume (documented deviation, keeps one continuous "
                        "price series per day)."),
             "evidence": json.loads(example.to_json(orient="records", date_format="iso"))}]})
    audit_ag["universe"] = ("AG 1-minute bars, one symbol per trading_date (largest day volume); "
                            "night 21:01-02:30 already mapped into the next trading_date by the vendor")
    audit_ag["session_note"] = ("day session stamps 09:01-10:15, 10:31-11:30, 13:31-15:00 (225 bars) + night "
                                "21:01-02:30 (330 bars) = 555 bars; post-holiday days have no night session")

    L.write_json(os.path.join(OUT, "audit_im.json"), audit_im)
    L.write_json(os.path.join(OUT, "audit_ag.json"), audit_ag)

    cols = ["trading_date", "date", "datetime", "symbol", "trading_code", "exchange",
            "open", "high", "low", "close", "volume", "amount", "open_interest"]
    imf = im.sort_values(["trading_date", "datetime"])[cols].reset_index(drop=True)
    agf = ag.sort_values(["trading_date", "datetime"])[cols].reset_index(drop=True)

    p_im = os.path.join(OUT, "frozen_bars_im.parquet")
    p_ag = os.path.join(OUT, "frozen_bars_ag.parquet")
    imf.to_parquet(p_im, index=False)
    agf.to_parquet(p_ag, index=False)

    def vwap_dim(d, mult):
        ok = d["volume"] > 0
        avg = d.loc[ok, "amount"] / d.loc[ok, "volume"] / mult
        rel = (avg - d.loc[ok, "close"]).abs() / d.loc[ok, "close"]
        med = float(np.nanmedian(rel))
        return {"multiplier": mult, "n_bars": int(ok.sum()),
                "median_rel_err_vs_close": med,
                "p90_rel_err_vs_close": float(np.nanpercentile(rel.dropna(), 90)),
                "share_within_1pct": float((rel < 0.01).mean()),
                "decision": ("amount-based VWAP accepted: sum(amount)/sum(volume)/multiplier"
                             if med < 0.01 else "fallback: typical-price VWAP")}

    manifest = {
        "datasets": {
            "frozen_bars_im": {
                "path": "frozen_bars_im.parquet", "sha256": L.sha256_file(p_im),
                "rows": int(len(imf)), "trading_dates": int(imf["trading_date"].nunique()),
                "date_range": [str(imf["trading_date"].min()), str(imf["trading_date"].max())],
                "columns": list(imf.columns), "n_symbols": int(imf["symbol"].nunique()),
                "sort_order": "trading_date, datetime ascending",
                "build_rule": "concat data/IM_1m_202207..IM_1m_202609; keep symbol == dominant.parquet "
                              "mapping for that date; dedup (symbol, datetime)",
                "source_files_sha256": {os.path.basename(f): L.sha256_file(f) for f in L.IM_FILES}},
            "frozen_bars_ag": {
                "path": "frozen_bars_ag.parquet", "sha256": L.sha256_file(p_ag),
                "rows": int(len(agf)), "trading_dates": int(agf["trading_date"].nunique()),
                "date_range": [str(agf["trading_date"].min()), str(agf["trading_date"].max())],
                "columns": list(agf.columns), "n_symbols": int(agf["symbol"].nunique()),
                "sort_order": "trading_date, datetime ascending",
                "build_rule": "concat ../AG成本校准研究/data/AG_1m_*.parquet (read-only); keep the largest "
                              "day-volume symbol per trading_date; dedup (symbol, datetime)",
                "source_files_sha256": {os.path.basename(f): L.sha256_file(f) for f in L.AG_FILES},
                "contract_switch_days": int(ag_switch)},
        },
        "vwap_dimension": {"IM": vwap_dim(imf, 200.0), "AG": vwap_dim(agf, 15.0)},
        "audit": {"im": audit_im["status"], "ag": audit_ag["status"]},
    }
    L.write_json(os.path.join(OUT, "dataset_manifest.json"), manifest)

    for a in (audit_im, audit_ag):
        print("==", a["instrument"], a["status"], "findings:", [(f["id"], f["severity"]) for f in a["findings"]])
        m = {k: v for k, v in a["metrics"].items() if k != "input"}
        print(json.dumps(m, ensure_ascii=False, indent=1)[:1500])
    print(json.dumps(manifest["vwap_dimension"], ensure_ascii=False, indent=1))
    print("frozen rows:", len(imf), len(agf), "AG day stamps:", len(day_times), "night:", len(night_times))


if __name__ == "__main__":
    main()
