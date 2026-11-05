"""Step 0 - data authenticity spot check.

Re-pulls 2025-09 IM 1-minute bars through the PandaData gateway (get_future_min)
and compares them row-by-row against data/IM_1m_202509.parquet after the
dominant.parquet mapping filter.

Gateway cap: each get_future_min call returns at most 1000 rows, so the re-pull
is a documented sample (full-session days + the 14:45-15:00 close window of every
trading day in the month) rather than the whole 5280-bar month in one call.
"""
from __future__ import annotations

import json
import os

import pandas as pd

import q3lib as L

OUT = L.ROOT
WORK = L.WORK


def load_pull():
    with open(os.path.join(WORK, "pandadata_pull_raw.json"), encoding="utf-8") as f:
        payloads = json.load(f)
    frames = []
    for p in payloads:
        df = pd.DataFrame(p["rows"], columns=p["columns"])
        df["_pull_params"] = json.dumps(p["params"], sort_keys=True, ensure_ascii=False)
        df["_gateway_sha256"] = p.get("sha256")
        frames.append(df)
    pull = pd.concat(frames, ignore_index=True)
    pull["datetime"] = pd.to_datetime(pull["datetime"])
    pull = pull.drop_duplicates(subset=["symbol", "datetime"]).reset_index(drop=True)
    return pull, payloads


def main():
    pull, payloads = load_pull()

    raw = L.load_im_raw()
    raw_sep = raw[raw["trading_date"].str.startswith("202509")]
    dm = L.load_dominant()
    dom_sep = L.build_im_dominant(raw_sep, dm)

    merged = pull.merge(
        dom_sep[["symbol", "datetime", "open", "high", "low", "close", "volume", "trading_date"]],
        on=["symbol", "datetime"], how="left", suffixes=("_pull", "_local"))

    fields = ["open", "high", "low", "close", "volume"]
    n_pull = len(merged)
    matched = merged["trading_date_local"].notna()
    n_unmatched = int((~matched).sum())

    per_field = {}
    row_all_equal = pd.Series(True, index=merged.index)
    for fld in fields:
        a = merged[f"{fld}_pull"]
        b = merged[f"{fld}_local"]
        eq = (a.astype(float) == b.astype(float)) & matched
        eq = eq.fillna(False)
        per_field[fld] = round(float(eq.sum()) / max(n_pull, 1), 6)
        row_all_equal &= eq
    if n_pull:
        worst_cols = ["symbol", "datetime"] + [f"{f}_pull" for f in fields] + [f"{f}_local" for f in fields]
        worst = merged.loc[~row_all_equal, worst_cols].head(5)
    else:
        worst = merged.head(0)

    # all pulled bars must be the dominant contract for their trading date
    dom_check = pull.merge(dm[["date", "symbol"]].rename(columns={"symbol": "dom_symbol"}),
                           left_on=pull["datetime"].dt.strftime("%Y%m%d"), right_on="date", how="left")
    is_dom = (dom_check["symbol"] == dom_check["dom_symbol"]).fillna(False)

    result = {
        "check": "panda_data get_future_min re-pull vs data/IM_1m_202509.parquet",
        "status": "pass" if (n_unmatched == 0 and all(v == 1.0 for v in per_field.values())) else "warning",
        "gateway": {
            "method": "get_future_min",
            "base_url": os.environ.get("PANDA_DATA_BASE_URL"),
            "per_call_row_cap": 1000,
            "n_calls": len(payloads),
            "calls": [
                {"params": p["params"], "row_count": p["row_count"], "total_rows": p["total_rows"],
                 "truncated": p["truncated"], "payload_sha256": p.get("sha256")}
                for p in payloads
            ],
        },
        "sample": {
            "trading_month": "2025-09 (22 trading days, 2 contracts: IM2509 dominant 09-01..09-15, "
                             "IM2512 dominant 09-16..09-30)",
            "n_pulled_bars": int(n_pull),
            "coverage": "full sessions of 2025-09-04 and 2025-09-15 + 14:45-15:00 window of all 22 "
                        "trading days (both dominant contracts)",
            "n_pulled_bars_that_are_dominant": int(is_dom.sum()),
            "n_local_dominant_bars_in_month": int(len(dom_sep)),
            "share_of_month_dominant_bars_checked": round(n_pull / max(len(dom_sep), 1), 4),
        },
        "comparison": {
            "matched_rows": int(matched.sum()),
            "unmatched_rows": n_unmatched,
            "exact_match_rate_per_field": per_field,
            "all_ohclv_equal_rate": round(float(row_all_equal.sum()) / max(n_pull, 1), 6),
            "worst_examples": json.loads(worst.to_json(orient="records", date_format="iso")),
        },
    }
    L.write_json(os.path.join(OUT, "step0_repull_check.json"), result)
    print(json.dumps({k: result[k] for k in ("status", "sample", "comparison")},
                     ensure_ascii=False, indent=1)[:2500])


if __name__ == "__main__":
    main()
