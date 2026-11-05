"""Step 9 - machine-readable key numbers for the report."""
from __future__ import annotations

import json
import os

import pandas as pd

import q3lib as L

OUT = L.ROOT


def raise_on_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def j(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def _json_safe(o):
    """Recursively replace NaN floats with None so the output is strict JSON."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, float) and (o != o):
        return None
    return o


def main():
    step0 = j("step0_repull_check.json")
    audit_im, audit_ag = j("audit_im.json"), j("audit_ag.json")
    dman = j("dataset_manifest.json")
    run = j("run_manifest.json")
    oos = j("oos_summary.json")
    sens = j("sensitivity_im.json")
    ag = j("ag_robustness.json")
    fr = j("failure_regimes.json")
    unc = j("uncertainty_im.json")
    ut = j("unit_test_results.json")
    n_tests = int(ut["n_tests"])
    n_pass = int(ut["n_pass"])
    n_results = len(ut["results"])
    n_pass_from_results = sum(1 for r in ut["results"] if r.get("pass") is True)
    if not (n_tests == n_results and n_pass == n_pass_from_results and n_pass == n_tests):
        raise SystemExit(
            "unit_test_results.json is inconsistent: "
            f"n_tests={n_tests}, len(results)={n_results}, "
            f"n_pass={n_pass}, pass_in_results={n_pass_from_results}"
        )
    proxy = j("proxy_signal_comparison.csv") if False else None
    proxy_df = pd.read_csv(os.path.join(OUT, "proxy_signal_comparison.csv"))
    lat = pd.DataFrame(sens["latency_curve"])
    cost = pd.DataFrame(sens["cost_grid"])
    isg = pd.DataFrame(run["is_grid"])

    ret = sens["value_retention"]
    eligible = isg[isg["n_trades"] >= 200].sort_values("sharpe", ascending=False)

    kn = {
        "study": "LSY04-Q3 分钟级日内信号（VWAP 偏离均值回归）在延迟与成本后的价值保留",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "headline": {
            "is_net_sharpe": float(eligible.iloc[0]["sharpe"]),
            "oos_net_sharpe": float(oos["oos"]["sharpe"]),
            "oos_net_pnl_cny_per_lot": float(oos["oos"]["net_pnl"]),
            "B0_sharpe_k0_zerocost": float(ret["B0_sharpe"]),
            "value_retention_vs_B0": float(ret["value_retention_vs_B0"]),
            "value_retention_clipped": float(ret["value_retention_clipped_at_0"]),
            "latency_only_retention": float(ret["latency_only_retention"]),
            "slippage_only_retention": float(ret["slippage_only_retention"]),
            "cost_to_edge_ratio": float(ret["cost_to_edge_ratio"]),
            "breakeven_slip_ticks_at_published_fee": sens["breakeven"]["slip_ticks_by_fee"]["0.00023"],
            "breakeven_fee_rate_at_1tick_slip": sens["breakeven"]["fee_close_rate_by_slip"]["1.0"],
            "latency_half_life_bars_zerocost": None,
            "latency_shape_note": ag["comparison"]["IM"].get("latency_shape_note"),
            "ag_transfer_verdict": "fails: AG B0 (k=0, zero cost) Sharpe < 0 -> no value to retain",
        },
        "data_authenticity_check": {
            "status": step0["status"],
            "method": "panda_data get_future_min re-pull vs data/IM_1m_202509.parquet (dominant filtered)",
            "n_bars_compared": step0["sample"]["n_pulled_bars"],
            "share_of_month_dominant_bars_checked": step0["sample"]["share_of_month_dominant_bars_checked"],
            "exact_match_rate_per_field": step0["comparison"]["exact_match_rate_per_field"],
            "all_ohclv_equal_rate": step0["comparison"]["all_ohclv_equal_rate"],
            "gateway_row_cap_note": step0["gateway"]["per_call_row_cap"],
        },
        "audit": {
            "IM": {"status": audit_im["status"], "bars": audit_im["metrics"]["n_rows"],
                   "trading_dates": audit_im["metrics"]["n_trading_dates"],
                   "bars_per_day": audit_im["metrics"]["bars_per_day"]["min"],
                   "dup": audit_im["metrics"]["dup_timestamp_rows"],
                   "gaps": audit_im["metrics"]["groups_with_gaps"],
                   "ohlcv_violations": audit_im["metrics"]["ohlcv"],
                   "findings": [f["id"] for f in audit_im["findings"]]},
            "AG": {"status": audit_ag["status"], "bars": audit_ag["metrics"]["n_rows"],
                   "trading_dates": audit_ag["metrics"]["n_trading_dates"],
                   "full_session_bars": 555, "short_days": audit_ag["metrics"]["bars_per_day"]["n_short_days"],
                   "missing_night_bars": audit_ag["metrics"]["bars_missing_night_total"],
                   "findings": [f["id"] for f in audit_ag["findings"]]},
        },
        "frozen_datasets": {k: {"sha256": v["sha256"], "rows": v["rows"], "date_range": v["date_range"]}
                            for k, v in dman["datasets"].items()},
        "vwap_dimension": {k: {"decision": v["decision"], "median_rel_err_vs_close": v["median_rel_err_vs_close"]}
                           for k, v in dman["vwap_dimension"].items()},
        "unit_tests": {"n_tests": n_tests, "n_pass": n_pass, "file": "unit_test_results.json",
                       "coverage": ["no look-ahead (perturb future bars)", "per-day VWAP/sigma reset",
                                    "no entry after 14:30", "last-bar signal never fills",
                                    "k-latency fill = open of bar t+k", "adverse cost direction",
                                    "forced intraday flat", "real-data smoke test"]},
        "contract_and_cost": {
            "contract_detail_source": "PandaData get_future_detail (4a)",
            "IM": {"multiplier": 200.0, "tick": 0.2, "margin_rate": 0.12,
                   "fee_open": run["cost_table_im"]["fee_open"], "fee_close": run["cost_table_im"]["fee_close"],
                   "slip_ticks_per_side": run["cost_table_im"]["slip_ticks"],
                   "source_fee": "README §4 initial values - get_future_detail exposes no commission field"},
            "AG": {"multiplier": 15.0, "tick": 1.0, "margin_rate": 0.20, "slip_ticks_per_side": 1.0,
                   "fee_rate_per_side": 0.00005,
                   "source": "AG成本校准研究 README §4-5 (2 tick round trip baseline + 万0.5 scenario)"},
        },
        "sample_split": run["sample_split"],
        "frozen_params": run["frozen_params"],
        "is": {
            "window": run["sample_split"]["IS"], "selection_rule": run["is_selection_rule"],
            "n_configs": int(len(isg)),
            "selected": {"theta_in": run["frozen_params"]["theta_in"],
                         "theta_out": run["frozen_params"]["theta_out"],
                         "trend_guard": run["frozen_params"]["trend_guard"],
                         "sharpe": float(eligible.iloc[0]["sharpe"]),
                         "net_pnl": float(eligible.iloc[0]["net_pnl"]),
                         "n_trades": int(eligible.iloc[0]["n_trades"])},
            "best_unconstrained": {"theta_in": float(isg.iloc[0]["theta_in"]),
                                   "theta_out": float(isg.iloc[0]["theta_out"]),
                                   "trend_guard": bool(isg.iloc[0]["trend_guard"]),
                                   "sharpe": float(isg.iloc[0]["sharpe"]),
                                   "n_trades": int(isg.iloc[0]["n_trades"]),
                                   "note": "highest IS Sharpe but below the 200-trade floor -> not eligible"},
            "n_configs_with_positive_net_sharpe": int((isg["sharpe"] > 0).sum()),
            "gross_sharpe_range": [float(isg["sharpe_gross"].min()), float(isg["sharpe_gross"].max())],
        },
        "oos": {
            "window": oos["oos_window"], "embargo_window": oos["embargo_window"],
            "n_days": oos["n_oos_days"], "n_trades": oos["oos"]["n_trades"],
            "net_pnl": oos["oos"]["net_pnl"], "gross_pnl": oos["oos"]["gross_pnl"],
            "slip_cost": oos["oos"]["slip_cost"], "fee_cost": oos["oos"]["fee_cost"],
            "net_sharpe": oos["oos"]["sharpe"], "sharpe_definition": "mean/std of daily net PnL x sqrt(252), "
                                                                    "zero-PnL days included",
            "max_drawdown": oos["oos"]["max_drawdown"], "win_rate": oos["oos"]["win_rate"],
            "avg_hold_bars": oos["oos"]["avg_hold_bars"],
            "B0_k0_zerocost": {"sharpe": oos["B0_k0_zerocost"]["sharpe"], "net_pnl": oos["B0_k0_zerocost"]["net_pnl"]},
            "k1_zerocost": {"sharpe": oos["k1_zerocost"]["sharpe"], "net_pnl": oos["k1_zerocost"]["net_pnl"]},
            "monthly": oos["monthly"],
            "n_negative_months": int(sum(1 for m in oos["monthly"] if m["net_pnl"] < 0)),
            "n_months": len(oos["monthly"]),
        },
        "latency_curve_im": json.loads(lat.to_json(orient="records")),
        "latency_curve_note": sens.get("latency_curve_note"),
        "cost_grid_im": json.loads(cost.to_json(orient="records")),
        "breakeven": sens["breakeven"],
        "value_accounting": ret,
        "value_retention_by_cost_regime": {
            "B0_k0_zerocost": {"sharpe": ret["B0_sharpe"], "retention": 1.0,
                               "note": "idealized; not achievable"},
            "k1_zerocost": {"sharpe": ret["k1_zerocost_sharpe"], "retention": ret["latency_only_retention"],
                            "note": "latency only"},
            "B1_like_im_2tick_rt_fee_0.5bp": {"sharpe": sens["b1_scenario"]["sharpe"],
                                              "net_pnl": sens["b1_scenario"]["net_pnl"],
                                              "retention": sens["b1_scenario"]["retention_vs_B0"],
                                              "cost_per_trade_cny": sens["b1_scenario"]["cost_per_trade_cny"],
                                              "note": "AG-calibrated cost level applied to IM: 1 tick/side + 万0.5 both "
                                                      "legs (computed by step6 b1_scenario, not hardcoded)"},
            "published_im_fee_2.3bp_1tick": {"sharpe": ret["net_sharpe_frozen_cost"],
                                             "net_pnl": ret["net_pnl_frozen_cost"],
                                             "retention": ret["value_retention_vs_B0"],
                                             "cost_per_trade_cny": ret["total_cost_per_trade_cny"],
                                             "note": "frozen baseline cost (README §4 fee schedule, 1 tick/side)"},
        },
        "uncertainty": {
            "method": unc["method"],
            "sharpe_ci": unc["sharpe_ci"],
            "retention_ratio_ci": unc["retention_ratio_ci"],
            "morning_afternoon_half_stability": unc["morning_afternoon_half_stability"],
            "latency_k_ci_pointer": unc.get("latency_k_ci_pointer"),
            "note": unc["note"],
        },
        "ag_robustness": {
            "latency_curve": json.loads(pd.DataFrame(ag["ag_latency_curve"]).to_json(orient="records")),
            "comparison": ag["comparison"],
            "gross_edge_diagnostic": ag["ag_gross_edge_diagnostic"],
            "verdict": "AG transfer fails even at k=0 with zero cost (B0 Sharpe negative): the frozen IM contract "
                       "carries no positive value on AG, so a retention ratio is not defined; the naive transfer's "
                       "loss is dominated by the 02:30-09:01 session-pause trades in the IS window and by a "
                       "wrong-signed edge in the OOS window",
        },
        "failure_conditions": fr["failure_conditions"],
        "failure_regime_thresholds": fr["thresholds_frozen_from_IS"],
        "failure_regimes": json.loads(pd.DataFrame(fr["regimes"]).to_json(orient="records")),
        "proxy_signal": {
            "label": "分钟成交量代理，非订单流失衡 (minute-volume proxy, NOT order-flow imbalance / OFI)",
            "rows": json.loads(proxy_df.to_json(orient="records")),
            "is_valid": bool(fr["proxy_is_valid"]),
            "definition": "flow_imbalance = sum_30(((close-low)/(high-low)-0.5)*2*vol)/sum_30(vol), then z-scored "
                          "over 30 bars; identical entry/exit/guard/cost framework",
        },
        "ofi_upgrade": {
            "decision": "not立项 this cycle",
            "evidence_file": "ofi_evidence.json",
            "local_inventory": "minute bars only (IM, AG); no futures/A-share order book, L2 or tick-by-tick data; "
                               "single-day convertible-bond sample cannot support an OFI panel",
        },
        "scope_boundaries": [
            "分钟成交量代理一律称「分钟成交量代理」，不得称为订单流失衡 / OFI",
            "OFI 升阶需真实盘口/L2/逐笔数据，本期不立项",
            "不开发执行调度/算法（Q16 范围），不做盘口微观结构建模",
            "1 手固定仓位结论不代表真实大单市场冲击；结论限于 CFFEX/SHFE 公示费率与模拟成交口径",
            "k=0 为不可实现的理想上界，仅作衰减参照",
            "费用率为 README §4 初值，get_future_detail 无费率字段，未能在本会话复核公示值",
        ],
    }
    L.write_json(os.path.join(OUT, "key_numbers.json"), _json_safe(kn))
    with open(os.path.join(OUT, "key_numbers.json"), encoding="utf-8") as f:
        json.loads(f.read(), parse_constant=raise_on_constant)
    print("key_numbers.json: strict JSON parse OK")
    print(json.dumps(kn["headline"], ensure_ascii=False, indent=1))
    print("\nfiles:")
    for f in sorted(os.listdir(OUT)):
        if os.path.isfile(os.path.join(OUT, f)):
            print("  ", f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
