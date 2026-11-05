"""Read-only delivery self-check for LSY04-Q3 (v4).

Run from this directory:  python verify_delivery.py

Checks the handover checklist item by item and exits non-zero on any failure.
In the desensitized package it runs 14 core checks and skips the platform-session
check unless QS_SESSION_DIR / QS_SESSION_IDS are provided. It writes nothing.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys

import pandas as pd

import q3lib as L

OUT = L.ROOT
K_GRID = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]

FROZEN_SHA256 = {
    "run_manifest.json": "a505f62dbc5a0e954cf3a1f1f642f08c93542ae0d09b7395be6559c02e1ab301",
    "frozen_bars_im.parquet": "79f6f91251d90afa198f5ae46a94980a6a5d31d07dbf740591106f4c716b797f",
    "frozen_bars_ag.parquet": "fdb465ab1f49bbcb116aa750267039db671c9713ebc4d2a2898f5032d7f346ef",
    "oos_summary.json": "2a4caef19f0f12e1d1b4b920a4ca214f7b22b09fa9ec6f0440846df0e43d2ebb",
    "oos_trades.csv": "94e8cb9a3a9c7284f457ef1510d45d07cf8a19e4d6c2883716612d153ef23d3c",
}

# Platform session logs are not bundled with the desensitized package.
# To enable the optional platform-session check, set:
#   QS_SESSION_DIR=<directory containing session-*/session.jsonl.zstd>
#   QS_SESSION_IDS=<comma-separated session directory names>

_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _raise_constant(value):
    raise ValueError(f"non-strict JSON constant: {value}")


def load(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=_raise_constant)


def read_text(name: str) -> str:
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return f.read()


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(s: str) -> str:
    return s.replace("−", "-").replace("\u00a0", " ").replace("*", "").replace(" ", "")


def _first_num(s: str):
    m = _NUM_RE.search(_norm(s))
    return float(m.group(0).replace(",", "")) if m else None


def _all_nums(s: str):
    return [float(x.replace(",", "")) for x in _NUM_RE.findall(_norm(s))]


def check_json():
    files = sorted(
        f for f in glob.glob(os.path.join(OUT, "*.json"))
        if os.path.basename(f) != "delivery_check.json"
    )
    bad = []
    for f in files:
        try:
            load(f)
        except Exception as e:
            bad.append(f"{os.path.basename(f)}: {type(e).__name__}: {e}")
    return not bad, {"n_json": len(files), "bad": bad}


def check_hashes():
    actual = {name: sha256(os.path.join(OUT, name)) for name in FROZEN_SHA256}
    bad = [
        {"file": name, "expected": expected, "actual": actual[name]}
        for name, expected in FROZEN_SHA256.items()
        if actual[name] != expected
    ]
    dman = load(os.path.join(OUT, "dataset_manifest.json"))
    for stem, filename in (("frozen_bars_im", "frozen_bars_im.parquet"),
                           ("frozen_bars_ag", "frozen_bars_ag.parquet")):
        expected = dman["datasets"][stem]["sha256"]
        if actual[filename] != expected:
            bad.append({"file": filename, "expected": expected, "actual": actual[filename],
                        "source": "dataset_manifest"})
    return not bad, {"n_checked": len(actual), "bad": bad}


def check_oos():
    oos = load(os.path.join(OUT, "oos_summary.json"))
    kn = load(os.path.join(OUT, "key_numbers.json"))
    sens = load(os.path.join(OUT, "sensitivity_im.json"))
    head = kn["headline"]
    expected = {
        "net_sharpe": -0.2932135170977776,
        "net_pnl": -20757.643119998793,
        "n_trades": 134,
        "n_oos_days": 231,
        "B0_sharpe": 0.7054082027969119,
        "k1_gross_sharpe": 0.5982242860505654,
        "B1_sharpe": 0.15663437520362516,
        "cost_to_edge": 1.4863552746016453,
    }
    got = {
        "net_sharpe": oos["oos"]["sharpe"],
        "net_pnl": oos["oos"]["net_pnl"],
        "n_trades": oos["oos"]["n_trades"],
        "n_oos_days": oos["n_oos_days"],
        "B0_sharpe": oos["B0_k0_zerocost"]["sharpe"],
        "k1_gross_sharpe": oos["k1_zerocost"]["sharpe"],
        "B1_sharpe": sens["b1_scenario"]["sharpe"],
        "cost_to_edge": sens["value_retention"]["cost_to_edge_ratio"],
    }
    problems = []
    for key, exp in expected.items():
        act = got[key]
        tol = 0.0 if key in ("n_trades", "n_oos_days") else (1e-9 if key in ("net_pnl", "cost_to_edge") else 1e-12)
        if tol == 0.0:
            if int(act) != int(exp):
                problems.append(f"{key}: {act} != {exp}")
        elif abs(float(act) - float(exp)) > tol:
            problems.append(f"{key}: {act} != {exp}")
    pairs = [
        ("kn.oos_net_sharpe", head["oos_net_sharpe"], oos["oos"]["sharpe"]),
        ("kn.oos_net_pnl", head["oos_net_pnl_cny_per_lot"], oos["oos"]["net_pnl"]),
        ("kn.B0", head["B0_sharpe_k0_zerocost"], oos["B0_k0_zerocost"]["sharpe"]),
        ("kn.B1", kn["value_retention_by_cost_regime"]["B1_like_im_2tick_rt_fee_0.5bp"]["sharpe"],
         sens["b1_scenario"]["sharpe"]),
        ("kn.cost_to_edge", head["cost_to_edge_ratio"], sens["value_retention"]["cost_to_edge_ratio"]),
    ]
    for label, a, b in pairs:
        if abs(float(a) - float(b)) > 1e-12:
            problems.append(f"{label}: {a} != {b}")
    return not problems, {"headline": got, "problems": problems}


def check_latency():
    lat = pd.read_csv(os.path.join(OUT, "latency_curve_im.csv"), encoding="utf-8-sig")
    oos = load(os.path.join(OUT, "oos_summary.json"))
    required = [
        "k", "sharpe_net", "net_pnl", "n_trades", "sharpe_zerocost_k",
        "net_ci_lo", "net_ci_hi", "net_ci_crosses_zero",
        "gross_ci_lo", "gross_ci_hi", "gross_ci_crosses_zero",
        "avg_hold_bars", "gross_per_trade", "retention_zerocost_vs_B0",
    ]
    problems = []
    missing = [c for c in required if c not in lat.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    if len(lat) != 10:
        problems.append(f"rows {len(lat)} != 10")
    k_values = list(lat["k"].astype(int)) if "k" in lat.columns else []
    if k_values != K_GRID:
        problems.append(f"k grid {k_values} != {K_GRID}")
    if len(lat) and "net_ci_crosses_zero" in lat.columns and not bool(lat["net_ci_crosses_zero"].all()):
        problems.append("net CI does not all cross zero")
    if len(lat) and "gross_ci_crosses_zero" in lat.columns and not bool(lat["gross_ci_crosses_zero"].all()):
        problems.append("gross CI does not all cross zero")
    if len(lat) == 10:
        r0, r1, r12 = lat.iloc[0], lat.iloc[1], lat.iloc[-1]
        if abs(float(r0["sharpe_zerocost_k"]) - oos["B0_k0_zerocost"]["sharpe"]) > 1e-12:
            problems.append("k=0 gross != B0")
        if abs(float(r1["sharpe_net"]) - oos["oos"]["sharpe"]) > 1e-12:
            problems.append("k=1 net != OOS net")
        if abs(float(r1["net_pnl"]) - oos["oos"]["net_pnl"]) > 1e-9:
            problems.append("k=1 net_pnl != OOS net_pnl")
        if int(r1["n_trades"]) != int(oos["oos"]["n_trades"]):
            problems.append("k=1 n_trades != OOS n_trades")
        if not (float(r12["sharpe_net"]) > 0):
            problems.append("k=12 net point estimate not positive")
        if not (float(r12["retention_zerocost_vs_B0"]) > 1):
            problems.append("k=12 gross/B0 not > 1 (disclosure anchor)")
    return not problems, {"rows": len(lat), "k": k_values, "problems": problems}


def check_report_table():
    text = read_text("报告.md")
    if "### 8.1" not in text or "### 8.2" not in text:
        return False, {"problems": ["§8.1 or §8.2 not found"]}
    sec = text.split("### 8.1", 1)[1].split("### 8.2", 1)[0]
    rows = []
    for ln in sec.splitlines():
        ln = ln.strip()
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) < 9:
            continue
        if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
            continue
        k = _first_num(cells[0])
        if k is None or int(k) not in K_GRID:
            continue
        rows.append((int(k), cells))
    lat = pd.read_csv(os.path.join(OUT, "latency_curve_im.csv"), encoding="utf-8-sig").set_index("k")
    problems = []
    seen = []
    for k, cells in rows:
        seen.append(k)
        if k not in lat.index:
            problems.append(f"k={k} not in CSV")
            continue
        r = lat.loc[k]
        ci = _all_nums(cells[2])
        reported = {
            "net_sharpe": _first_num(cells[1]),
            "net_ci_lo": ci[0] if len(ci) >= 2 else None,
            "net_ci_hi": ci[1] if len(ci) >= 2 else None,
            "net_pnl": _first_num(cells[3]),
            "n_trades": _first_num(cells[4]),
            "gross_sharpe": _first_num(cells[5]),
            "ratio_pct": _first_num(cells[6]),
            "avg_hold": _first_num(cells[7]),
            "gross_per_trade": _first_num(cells[8]),
        }
        expected = {
            "net_sharpe": (float(r["sharpe_net"]), 0.0051),
            "net_ci_lo": (float(r["net_ci_lo"]), 0.0051),
            "net_ci_hi": (float(r["net_ci_hi"]), 0.0051),
            "net_pnl": (float(r["net_pnl"]), 0.51),
            "n_trades": (float(r["n_trades"]), 0.0),
            "gross_sharpe": (float(r["sharpe_zerocost_k"]), 0.00051),
            "ratio_pct": (float(r["retention_zerocost_vs_B0"]) * 100.0, 0.051),
            "avg_hold": (float(r["avg_hold_bars"]), 0.051),
            "gross_per_trade": (float(r["gross_per_trade"]), 0.51),
        }
        for field, (exp, tol) in expected.items():
            rep = reported[field]
            if rep is None:
                problems.append(f"k={k} {field}: unparsed")
            elif tol == 0.0:
                if int(rep) != int(exp):
                    problems.append(f"k={k} {field}: {rep} != {exp}")
            elif abs(rep - exp) > tol:
                problems.append(f"k={k} {field}: {rep} != {exp} (tol {tol})")
    if seen != K_GRID:
        problems.append(f"table k grid {seen} != {K_GRID}")
    return not problems, {"n_rows": len(rows), "k": seen, "problems": problems}


def check_unit_tests():
    ut = load(os.path.join(OUT, "unit_test_results.json"))
    kn = load(os.path.join(OUT, "key_numbers.json"))
    n_tests, n_pass = int(ut["n_tests"]), int(ut["n_pass"])
    results = ut["results"]
    n_results = len(results)
    n_pass_results = sum(1 for r in results if r.get("pass") is True)
    problems = []
    if n_tests != n_results:
        problems.append(f"n_tests {n_tests} != len(results) {n_results}")
    if n_pass != n_pass_results:
        problems.append(f"n_pass {n_pass} != pass count {n_pass_results}")
    if n_pass != n_tests:
        problems.append(f"n_pass {n_pass} != n_tests {n_tests}")
    ku = kn["unit_tests"]
    if int(ku["n_tests"]) != n_tests or int(ku["n_pass"]) != n_pass:
        problems.append(f"key_numbers unit_tests {ku['n_tests']}/{ku['n_pass']} != {n_tests}/{n_pass}")
    ptr = kn["uncertainty"].get("latency_k_ci_pointer") or {}
    if ptr.get("n_k") != 10:
        problems.append(f"pointer n_k {ptr.get('n_k')} != 10")
    if not ptr.get("net_ci_all_cross_zero"):
        problems.append("pointer net CI not all crossing zero")
    if not ptr.get("gross_ci_all_cross_zero"):
        problems.append("pointer gross CI not all crossing zero")
    if ptr.get("k_values") != K_GRID:
        problems.append(f"pointer k {ptr.get('k_values')} != {K_GRID}")
    return not problems, {"n_tests": n_tests, "n_pass": n_pass,
                          "n_results": n_results, "problems": problems}


def check_threshold_provenance():
    man = load(os.path.join(OUT, "run_manifest.json"))
    problems = []
    rule = man.get("is_selection_rule", "")
    if "n_trades >= 200" not in rule:
        problems.append(f"is_selection_rule lacks n_trades >= 200: {rule!r}")
    frozen = pd.Timestamp(man["frozen_at"])
    oos_mtime = pd.Timestamp(os.path.getmtime(os.path.join(OUT, "oos_trades.csv")),
                             unit="s", tz="UTC")
    if not frozen < oos_mtime:
        problems.append(f"frozen_at {frozen} is not before oos_trades mtime {oos_mtime}")
    return not problems, {"is_selection_rule": rule, "frozen_at": str(frozen),
                          "oos_trades_mtime_utc": str(oos_mtime), "problems": problems}


def check_v4_docs():
    readme = read_text("README.md")
    report = read_text("报告.md")
    problems = []
    for label, text in (("README", readme), ("报告", report)):
        for needle in ("2026-10-26 互审修订", "is_selection_rule", "frozen_at"):
            if needle not in text:
                problems.append(f"{label}: missing {needle!r}")
    if "latency_k_ci_pointer" not in report:
        problems.append("报告: missing latency_k_ci_pointer")
    if "step10_uncertainty.py → step9_key_numbers.py" not in report:
        problems.append("报告 §0: missing corrected run order")
    if "## 附录 A" not in report or "## 附录 B" not in report:
        problems.append("报告: appendix A/B not found")
    else:
        appendix = report.split("## 附录 A", 1)[1].split("## 附录 B", 1)[0]
        a = appendix.find("python step10_uncertainty.py")
        b = appendix.find("python step9_key_numbers.py")
        c = appendix.find("python verify_delivery.py")
        if not (0 <= a < b < c):
            problems.append(f"报告附录 A order: step10={a}, step9={b}, verify={c}")
    return not problems, {"problems": problems}


def check_review():
    specs = {
        "review/审核报告.md": ["有条件通过"],
        "review/复审报告.md": ["1.00"],
        "review/v3核对.md": ["S3-3", "S3-4"],
    }
    problems = []
    for rel, needles in specs.items():
        path = os.path.join(OUT, rel)
        if not os.path.exists(path):
            problems.append(f"missing {rel}")
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for needle in needles:
            if needle not in text:
                problems.append(f"{rel}: missing {needle!r}")
    # Reviewer sandboxes/snapshots are intentionally not bundled in the
    # desensitized package; the three reports are the review evidence here.
    return not problems, {"problems": problems}


def check_sessions():
    session_dir = os.environ.get("QS_SESSION_DIR", "").strip()
    session_ids = [s.strip() for s in os.environ.get("QS_SESSION_IDS", "").split(",") if s.strip()]
    if not session_dir or not session_ids:
        return None, {"skipped": "platform session logs are not bundled; "
                                "see 平台留痕.json for the offline evidence record, "
                                "or set QS_SESSION_DIR and QS_SESSION_IDS to re-enable this check"}
    try:
        import zstandard as zstd
    except Exception as exc:
        return False, {"error": f"zstandard import failed: {exc}"}
    problems = []
    details = {}
    for sid in session_ids:
        path = os.path.join(session_dir, sid, "session.jsonl.zstd")
        if not os.path.exists(path):
            problems.append(f"missing {sid}")
            continue
        try:
            with open(path, "rb") as f:
                dctx = zstd.ZstdDecompressor()
                try:
                    reader = dctx.stream_reader(f, read_across_frames=True)
                except TypeError:
                    reader = dctx.stream_reader(f)
                raw = reader.read()
            text = raw.decode("utf-8", errors="replace")
            lines = text.splitlines()
            hits = [ln for ln in lines if "turn/end" in ln]
            completed = any("completed" in ln for ln in hits)
            details[sid] = {"bytes": len(raw), "lines": len(lines),
                            "turn_end": len(hits), "completed": completed}
            if not hits:
                problems.append(f"{sid}: no turn/end")
            elif not completed:
                problems.append(f"{sid}: turn/end not completed")
        except Exception as exc:
            problems.append(f"{sid}: {type(exc).__name__}: {exc}")
    return not problems, {"sessions": details, "problems": problems}


def check_structure():
    report = read_text("报告.md")
    required = [
        "## 0. 四项核心完成条件",
        "## 1. 数据真实性抽查",
        "## 8. 核心条件③",
        "## 11. 价值验收",
        "## 附录 C",
    ]
    missing = [s for s in required if s not in report]
    n_lines = len(report.splitlines())
    problems = []
    if missing:
        problems.append(f"missing sections: {missing}")
    if n_lines < 500:
        problems.append(f"report lines {n_lines} < 500")
    return not problems, {"lines": n_lines, "missing": missing, "problems": problems}


def check_recast():
    """The 万2.3 rung must reproduce the frozen OOS bit-for-bit; the whole ladder must be present."""
    path = os.path.join(OUT, "recast", "fee_scenarios.json")
    if not os.path.exists(path):
        return False, {"error": "missing recast/fee_scenarios.json"}
    rec = load(path)
    oos = load(os.path.join(OUT, "oos_summary.json"))
    problems = []

    anchor = rec.get("anchor_check", {})
    if not anchor.get("asserted"):
        problems.append("anchor_check.asserted is false")
    for key, ref in (("recast_frozen_sharpe", oos["oos"]["sharpe"]),
                     ("recast_frozen_net_pnl", oos["oos"]["net_pnl"])):
        if abs(float(anchor.get(key, float("nan"))) - float(ref)) > 1e-12:
            problems.append(f"anchor {key} != oos_summary ({anchor.get(key)} vs {ref})")

    rungs = rec.get("fee_scenarios_at_1tick", [])
    if len(rungs) != len(rec.get("fee_ladder", [])):
        problems.append(f"fee ladder length {len(rungs)} != {len(rec.get('fee_ladder', []))}")
    frozen_row = [r for r in rungs if r.get("is_frozen_initial")]
    cffex_row = [r for r in rungs if r.get("is_cffex_quoted")]
    if len(frozen_row) != 1:
        problems.append("expected exactly one frozen_initial rung")
    else:
        if abs(float(frozen_row[0]["net_sharpe"]) - float(oos["oos"]["sharpe"])) > 1e-12:
            problems.append("frozen rung net_sharpe != oos_summary")
        if abs(float(frozen_row[0]["net_pnl"]) - float(oos["oos"]["net_pnl"])) > 1e-9:
            problems.append("frozen rung net_pnl != oos_summary")
    if len(cffex_row) != 1:
        problems.append("expected exactly one cffex_quoted rung")
    elif abs(float(cffex_row[0]["fee_close_rate"]) - 0.000345) > 1e-12:
        problems.append("cffex_quoted rung is not 0.000345")

    env = rec.get("envelope", {})
    if env.get("both_published_rungs_negative") is not True:
        problems.append("both published rungs are not negative")
    if env.get("zero_slippage_still_negative_at_both") is not True:
        problems.append("zero-slippage envelope is not negative at both rungs")

    grid_path = os.path.join(OUT, "recast", "cost_grid_recast.csv")
    if not os.path.exists(grid_path):
        problems.append("missing recast/cost_grid_recast.csv")
    else:
        grid = pd.read_csv(grid_path)
        n_slip = len(rec.get("slip_ladder", []))
        n_fee = len(rec.get("fee_ladder", []))
        if len(grid) != n_slip * n_fee:
            problems.append(f"cost grid has {len(grid)} rows, expected {n_slip * n_fee}")
        if grid["fee_close_rate"].nunique() != n_fee:
            problems.append("cost grid lost a fee rung")

    lat_path = os.path.join(OUT, "recast", "latency_recast.csv")
    if not os.path.exists(lat_path):
        problems.append("missing recast/latency_recast.csv")
    else:
        lat = pd.read_csv(lat_path)
        if set(lat["fee_basis"].unique()) != {"frozen_initial", "cffex_quoted"}:
            problems.append("latency recast must carry both fee bases")
        if K_GRID and sorted(lat["k"].unique()) != K_GRID:
            problems.append(f"latency recast k grid {sorted(lat['k'].unique())} != {K_GRID}")

    return not problems, {
        "frozen_rung": frozen_row[0]["net_sharpe"] if frozen_row else None,
        "cffex_rung": cffex_row[0]["net_sharpe"] if cffex_row else None,
        "cffex_net_pnl": cffex_row[0]["net_pnl"] if cffex_row else None,
        "k12": rec.get("k12_at_both_rates"),
        "problems": problems,
    }


def check_regime_causality():
    """The ex-post rows must reproduce failure_regimes.csv, and the causal substitutes must exist."""
    path = os.path.join(OUT, "failure_regimes_causal.json")
    if not os.path.exists(path):
        return False, {"error": "missing failure_regimes_causal.json"}
    rec = load(path)
    problems = []
    check = rec.get("reproduction_check", {})
    if not check.get("ok"):
        problems.append(f"ex-post rows do not reproduce failure_regimes.csv: {check.get('problems')}")
    buckets = pd.DataFrame(rec.get("buckets", []))
    for var in ("r_t", "r_prev", "r_1130", "vol20", "vol20_prev"):
        if var not in set(buckets.get("variable", [])):
            problems.append(f"missing variable {var}")
    verdict = rec.get("verdict", {})
    if verdict.get("r_t_is_ex_post", {}).get("survives") is not False:
        problems.append("r_t is flagged as surviving a causal substitute; recompute before shipping")
    if verdict.get("vol20_is_ex_post", {}).get("survives") is not True:
        problems.append("vol20 high-bucket no longer survives the causal shift; update the report")
    return not problems, {
        "r_t_range_ex_post": verdict.get("r_t_is_ex_post", {}).get("ex_post_range_sharpe"),
        "r_t_range_causal": verdict.get("r_t_is_ex_post", {}).get("causal_r_prev_range_sharpe"),
        "vol20_high_causal": verdict.get("vol20_is_ex_post", {}).get("causal_vol20_prev_high_sharpe"),
        "problems": problems,
    }


def check_platform_evidence():
    """The bundled evidence must be complete, completed, and free of leaked paths."""
    path = os.path.join(OUT, "平台留痕.json")
    if not os.path.exists(path):
        return False, {"error": "missing 平台留痕.json"}
    rec = load(path)
    problems = []
    sessions = rec.get("sessions", [])
    if len(sessions) < 3:
        problems.append(f"expected at least 3 sessions, found {len(sessions)}")
    roles = {s.get("role") for s in sessions}
    for required in ("original", "revision", "v4_check"):
        if required not in roles:
            problems.append(f"missing session role {required}")
    for s in sessions:
        sid = s.get("session_id", "?")
        if s.get("error"):
            problems.append(f"{sid}: {s['error']}")
            continue
        if int(s.get("n_turns_end", 0)) < 1:
            problems.append(f"{sid}: no turn/end")
        if not s.get("completed"):
            problems.append(f"{sid}: turn/end not completed")
        if not s.get("jsonl_sha256"):
            problems.append(f"{sid}: no jsonl_sha256")
    blob = json.dumps(rec, ensure_ascii=False)
    # derived at run time: this file must not itself contain the strings it forbids
    home = os.path.expanduser("~")
    needles = [os.path.basename(home), os.path.join("C:" + os.sep + "Users"), "AppData",
               os.environ.get("USERPROFILE", "")]
    for needle in [n for n in needles if n and len(n) > 3]:
        if needle in blob:
            problems.append(f"leaked {needle!r}")
    if not rec.get("sanitisation", {}).get("self_check", {}).get("passed"):
        problems.append("sanitisation self_check did not pass")
    gaps = rec.get("coverage_gaps", {})
    if not gaps.get("not_executed_in_platform"):
        problems.append("coverage_gaps is empty; step10 must be disclosed as not run in-platform")
    # v6: the new steps must actually appear as executed in-platform
    executed = set(gaps.get("executed_in_platform") or [])
    for step in ("step11_fee_recast", "step12_regime_causality", "step14_dual_window",
                 "step15_morning_leg"):
        if step not in executed:
            problems.append(f"{step} is not recorded as executed in a platform session")
    return not problems, {
        "n_sessions": len(sessions),
        "total_events": rec.get("summary", {}).get("total_events"),
        "not_executed_in_platform": gaps.get("not_executed_in_platform"),
        "problems": problems,
    }


def check_report_version():
    """v6 markers must exist, and every v4/v5 marker must survive."""
    report = read_text("报告.md")
    problems = []
    for needle in ("版本**：v6", "### 5.3", "### 8.4", "### 10.5", "### C.4", "### C.5",
                   "## 13.", "## 14.", "## 15.", "## 16."):
        if needle not in report:
            problems.append(f"missing {needle!r}")
    for needle in ("万分之3.45", "−0.63", "recast/", "平台留痕.json", "入场时当日收盘尚不存在"):
        if needle not in report:
            problems.append(f"missing disclosure {needle!r}")
    if "样本最大 13:11）" in report and "合成样本" not in report:
        problems.append("T3 row still claims the full sample max entry is 13:11")
    return not problems, {"problems": problems}


def check_dual_window():
    """The 60+30 probe must be pre-registered, untuned, and internally consistent."""
    vdir = os.path.join(OUT, "variants", "dual_window")
    proto_path = os.path.join(vdir, "protocol.json")
    summ_path = os.path.join(vdir, "oos_summary.json")
    problems = []
    for p in (proto_path, summ_path,
              os.path.join(vdir, "is_grid.csv"), os.path.join(vdir, "latency_curve.csv"),
              os.path.join(vdir, "trades.csv")):
        if not os.path.exists(p):
            problems.append(f"missing {os.path.relpath(p, OUT)}")
    if problems:
        return False, {"problems": problems}

    proto = load(proto_path)
    summ = load(summ_path)
    if proto.get("no_tuning") is not True:
        problems.append("protocol.no_tuning is not true")
    if summ.get("no_tuning") is not True:
        problems.append("oos_summary.no_tuning is not true")
    if summ.get("is_grid_used_for_selection") is not False:
        problems.append("oos_summary.is_grid_used_for_selection must be false")
    for key in ("theta_in", "theta_out", "core_window", "local_window"):
        if key not in (proto.get("frozen_params") or {}):
            problems.append(f"protocol.frozen_params missing {key}")
    fp = proto.get("frozen_params") or {}
    if int(fp.get("core_window", 0)) != 60 or int(fp.get("local_window", 0)) != 30:
        problems.append("windows are not 60/30")
    # frozen thetas must equal the frozen manifest
    man = load(os.path.join(OUT, "run_manifest.json"))
    if abs(float(fp.get("theta_in", 0)) - float(man["frozen_params"]["theta_in"])) > 1e-12:
        problems.append("theta_in differs from the frozen manifest (that would be tuning)")
    if abs(float(fp.get("theta_out", 0)) - float(man["frozen_params"]["theta_out"])) > 1e-12:
        problems.append("theta_out differs from the frozen manifest (that would be tuning)")

    dual = summ.get("dual_window") or {}
    if set(dual) != {"frozen_initial", "cffex_quoted"}:
        problems.append(f"dual_window must carry both fee rungs, found {sorted(dual)}")
    else:
        if abs(float(dual["frozen_initial"]["fee_close_rate"]) - 0.00023) > 1e-12:
            problems.append("frozen_initial rung is not 0.00023")
        if abs(float(dual["cffex_quoted"]["fee_close_rate"]) - 0.000345) > 1e-12:
            problems.append("cffex_quoted rung is not 0.000345")
        if int(dual["frozen_initial"]["n_trades"]) != int(dual["cffex_quoted"]["n_trades"]):
            problems.append("fee rungs disagree on trade count")
    if not summ.get("scope_warning"):
        problems.append("scope_warning missing (must state this is not a candidate config)")

    return not problems, {
        "n_trades": dual.get("frozen_initial", {}).get("n_trades"),
        "gross_pnl": dual.get("frozen_initial", {}).get("gross_pnl"),
        "net_sharpe_frozen": dual.get("frozen_initial", {}).get("net_sharpe"),
        "net_sharpe_cffex": dual.get("cffex_quoted", {}).get("net_sharpe"),
        "problems": problems,
    }


def check_morning_leg():
    """All four pre-registered gates must exist and the verdict must follow the rule."""
    vpath = os.path.join(OUT, "variants", "morning_leg", "verdict.json")
    if not os.path.exists(vpath):
        return False, {"error": "missing variants/morning_leg/verdict.json"}
    rec = load(vpath)
    problems = []
    frozen = rec.get("gates_frozen_before_evaluation") or {}
    expected = {"G1_two_fee_rungs", "G2_confidence_bound", "G3_concentration", "G4_half_sample"}
    if set(frozen) != expected:
        problems.append(f"frozen gates mismatch: {sorted(frozen)}")
    gates = rec.get("gates") or []
    if {g.get("gate") for g in gates} != expected:
        problems.append("evaluated gates do not match the frozen set")
    n_pass = sum(1 for g in gates if g.get("pass"))
    if n_pass != rec.get("n_pass"):
        problems.append(f"n_pass {rec.get('n_pass')} != counted {n_pass}")
    verdict = rec.get("verdict")
    # the rule must be mechanically respected: all pass <=> executable
    if n_pass == len(gates) and verdict != "executable":
        problems.append("all gates passed but verdict is not executable")
    if n_pass < len(gates) and verdict != "rejected":
        problems.append("some gate failed but verdict is not rejected")
    failed = sorted(g.get("gate") for g in gates if not g.get("pass"))
    if failed != sorted(rec.get("failed_gates") or []):
        problems.append(f"failed_gates {rec.get('failed_gates')} != {failed}")
    if int(rec.get("trade_set", {}).get("n_morning", 0)) <= 0:
        problems.append("morning trade count is zero")
    return not problems, {"n_pass": n_pass, "n_gates": len(gates), "verdict": verdict,
                          "failed": failed, "problems": problems}


def check_skill_contract():
    """Section 13 must name all three skills and README must not overclaim."""
    report = read_text("报告.md")
    readme = read_text("README.md")
    problems = []
    for skill in ("skill-intraday-data-quality-auditor", "skill-microstructure-vwap-deviation",
                  "skill-minuteflow-alpha"):
        if skill not in report:
            problems.append(f"报告 §13 missing {skill}")
    for needle in ("## 13.", "可辩护", "不适用", "AccountBridge"):
        if needle not in report:
            problems.append(f"报告 missing {needle!r}")
    # README must state the difference, not just claim compliance
    for needle in ("与参考技能的差异", "单一 30 根", "60 分钟核心"):
        if needle not in readme:
            problems.append(f"README missing {needle!r}")
    if "参考 skill-microstructure-vwap-deviation 的信号契约" in readme:
        problems.append("README still claims it follows the skill contract without qualification")
    return not problems, {"problems": problems}


def main() -> int:
    checks = [
        ("json_strict_parse", check_json),
        ("frozen_sha256", check_hashes),
        ("oos_headline", check_oos),
        ("latency_curve", check_latency),
        ("report_table_8_1", check_report_table),
        ("unit_tests_consistency", check_unit_tests),
        ("s3_4_threshold_provenance", check_threshold_provenance),
        ("v4_docs", check_v4_docs),
        ("review_evidence", check_review),
        ("platform_sessions", check_sessions),
        ("recast_consistency", check_recast),
        ("regime_causality", check_regime_causality),
        ("platform_evidence", check_platform_evidence),
        ("dual_window", check_dual_window),
        ("morning_leg", check_morning_leg),
        ("skill_contract", check_skill_contract),
        ("report_version", check_report_version),
        ("report_structure", check_structure),
    ]
    results = []
    for cid, fn in checks:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, {"error": f"{type(exc).__name__}: {exc}"}
        results.append({"check": cid, "pass": None if ok is None else bool(ok), "detail": detail})
        status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"[{status}] {cid}: {json.dumps(detail, ensure_ascii=False)[:600]}")
    n_pass = sum(1 for r in results if r["pass"] is True)
    n_fail = sum(1 for r in results if r["pass"] is False)
    n_skip = sum(1 for r in results if r["pass"] is None)
    print(f"\n{n_pass}/{len(results)} checks passed, {n_skip} skipped, {n_fail} failed")
    if n_fail == 0:
        print("ALL PASS (with skips)" if n_skip else "ALL PASS")
        return 0
    print("FAILURES FOUND")
    return 1


if __name__ == "__main__":
    sys.exit(main())
