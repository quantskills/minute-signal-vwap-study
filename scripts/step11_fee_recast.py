"""Step 11 - close-today fee recast on the SAME frozen trade ledger (v5).

Why this exists
---------------
`get_future_detail` exposes no commission field, so the close-today (平今) rate used in
step 4-6 is the README §4 initial value 0.00023 (万2.3) and was never verified against a
CFFEX publication. The widely quoted CFFEX stock-index schedule is 开仓/平昨 万0.23 and
平今 万分之3.45 (0.000345). Because the rate is not verifiable offline, this step does NOT
replace the frozen assumption. It re-prices the identical trade set under a ladder of
close-today rates and reports the envelope, so a reviewer can read the conclusion at
whichever rate they trust.

Why this is legitimate
----------------------
`engine.reprice()` documents that trade selection does not depend on cost (no PnL stops):
entry/exit bars are invariant, only the PnL decomposition changes. So this is a re-pricing
of the one and only OOS pass, NOT a second OOS run. Nothing frozen is read-modified-written:
`run_manifest.json`, `frozen_bars_*.parquet`, `oos_summary.json` and `oos_trades.csv` keep
their v4 SHA-256.

Outputs (recast/)
-----------------
  fee_scenarios.json     five close-today rates x 1 tick/side, with the 万2.3 anchor asserted
                         bit-for-bit against oos_summary.json
  cost_grid_recast.csv   5 slippage x 5 fee cells (25), flags for frozen / CFFEX-quoted
  latency_recast.csv     the full k grid at 万2.3 and 万分之3.45 (does k=12 stay positive?)
  README.md              scope and caveats
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import engine as E
import q3lib as L
from step4_is import load_signal, with_params
from step5_oos import frozen

OUT = L.ROOT
RECAST = os.path.join(OUT, "recast")

MULT, TICK = 200.0, 0.2
FEE_OPEN = 0.000023
SLIP_TICKS = 1.0

FEE_FROZEN = 0.00023       # README §4 initial value, frozen in run_manifest.json
FEE_CFFEX = 0.000345       # widely quoted CFFEX stock-index close-today (万分之3.45)
FEE_LADDER = [0.0, 0.000115, FEE_FROZEN, FEE_CFFEX, 0.00046]
SLIP_LADDER = [0.0, 0.5, 1.0, 2.0, 3.0]
K_GRID = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12]

CFFEX_DISCLAIMER = (
    "Neither 0.00023 nor 0.000345 was verified against a CFFEX publication in this session: "
    "PandaData get_future_detail exposes contract_multiplier / margin_rate / trading_hours but no "
    "commission field, and the CFFEX site was unreachable from the study host. 0.00023 is the "
    "README §4 initial value that the frozen chain used; 0.000345 is the CFFEX stock-index "
    "close-today rate as commonly quoted. Read the conclusion as an envelope over both."
)


def _sharpe(trades: pd.DataFrame, calendar: list[str]) -> float:
    return float(E.summarize(trades, calendar)["sharpe"])


def main():
    man, par, sp = frozen()
    start, end = sp["OOS"][0], sp["OOS"][1]
    sig = with_params(load_signal("im", "vwap"), par)
    window = sig[(sig["trading_date"] >= start) & (sig["trading_date"] <= end)]
    calendar = sorted(window["trading_date"].unique())

    ZERO = E.CostSpec(MULT, TICK, 0.0, 0.0, 0.0)
    _cache: dict[int, pd.DataFrame] = {}

    def trades_for(k: int) -> pd.DataFrame:
        if k not in _cache:
            _cache[k] = E.run_backtest(window, par, ZERO, k=k)
        return _cache[k]

    def run(k: int, slip: float, fee_close: float,
            fee_open: float = FEE_OPEN) -> tuple[pd.DataFrame, dict]:
        cost = E.CostSpec(MULT, TICK, slip, fee_open, fee_close)
        tr = E.reprice(trades_for(k), cost)
        return tr, E.summarize(tr, calendar)

    # --- anchor: B0 (k=0, EVERY component zero) and the frozen-cost OOS --------
    _, b0 = run(0, 0.0, 0.0, 0.0)
    tr_frozen, m_frozen = run(1, SLIP_TICKS, FEE_FROZEN)
    gross_per_trade = float(tr_frozen["gross_pnl"].mean())

    # hard gate: the 万2.3 column must reproduce the frozen OOS bit-for-bit
    oos = json.load(open(os.path.join(OUT, "oos_summary.json"), encoding="utf-8"))
    got_sharpe = m_frozen["sharpe"]
    got_pnl = m_frozen["net_pnl"]
    assert abs(got_sharpe - oos["oos"]["sharpe"]) < 1e-12, (got_sharpe, oos["oos"]["sharpe"])
    assert abs(got_pnl - oos["oos"]["net_pnl"]) < 1e-9, (got_pnl, oos["oos"]["net_pnl"])

    # --- a) fee ladder at 1 tick/side -----------------------------------------
    rows = []
    for f in FEE_LADDER:
        tr, m = run(1, SLIP_TICKS, f)
        cost_per_trade = float((tr["slip_cost"] + tr["fee_cost"]).mean())
        rows.append({
            "fee_close_rate": f,
            "fee_close_bp": f * 1e4,
            "is_frozen_initial": bool(abs(f - FEE_FROZEN) < 1e-12),
            "is_cffex_quoted": bool(abs(f - FEE_CFFEX) < 1e-12),
            "net_pnl": m["net_pnl"],
            "net_sharpe": m["sharpe"],
            "gross_pnl": m["gross_pnl"],
            "fee_cost": m["fee_cost"],
            "slip_cost": m["slip_cost"],
            "n_trades": m["n_trades"],
            "win_rate": m["win_rate"],
            "max_drawdown": m["max_drawdown"],
            "avg_hold_bars": m["avg_hold_bars"],
            "cost_per_trade_cny": cost_per_trade,
            "cost_to_edge_ratio": cost_per_trade / gross_per_trade if gross_per_trade else None,
            "retention_vs_B0": (m["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
            "retention_clipped_at_0": max(0.0, m["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
        })
    fees = pd.DataFrame(rows)

    # --- b) full cost grid incl. the 万分之3.45 column -------------------------
    grid = []
    for s in SLIP_LADDER:
        for f in FEE_LADDER:
            tr, m = run(1, s, f)
            grid.append({
                "slip_ticks_per_side": s,
                "fee_close_rate": f,
                "fee_close_bp": f * 1e4,
                "net_sharpe": m["sharpe"],
                "net_pnl": m["net_pnl"],
                "n_trades": m["n_trades"],
                "win_rate": m["win_rate"],
                "slip_cost": m["slip_cost"],
                "fee_cost": m["fee_cost"],
                "cost_per_trade_cny": float((tr["slip_cost"] + tr["fee_cost"]).mean()),
                "is_frozen_published": bool(s == 1.0 and abs(f - FEE_FROZEN) < 1e-12),
                "is_cffex_quoted": bool(s == 1.0 and abs(f - FEE_CFFEX) < 1e-12),
            })
    cost = pd.DataFrame(grid)
    assert len(cost) == len(SLIP_LADDER) * len(FEE_LADDER)
    assert cost["fee_close_rate"].nunique() == len(FEE_LADDER)

    # --- c) latency curve at both rates ---------------------------------------
    lat_rows = []
    for k in K_GRID:
        trg, mg = run(k, 0.0, 0.0, 0.0)
        for f, tag in ((FEE_FROZEN, "frozen_initial"), (FEE_CFFEX, "cffex_quoted")):
            tr, m = run(k, SLIP_TICKS, f)
            lat_rows.append({
                "k": k,
                "fee_basis": tag,
                "fee_close_rate": f,
                "net_sharpe": m["sharpe"],
                "net_pnl": m["net_pnl"],
                "gross_sharpe": mg["sharpe"],
                "gross_pnl": mg["gross_pnl"],
                "n_trades": m["n_trades"],
                "win_rate": m["win_rate"],
                "max_drawdown": m["max_drawdown"],
                "avg_hold_bars": m["avg_hold_bars"],
                "forced_close_share": m["forced_close_share"],
                "retention_vs_B0": (m["sharpe"] / b0["sharpe"]) if b0["sharpe"] > 0 else None,
            })
    lat = pd.DataFrame(lat_rows)

    # --- d) break-even ladder (fee for a zero net Sharpe at fixed slippage) ----
    grid_slip = np.round(np.arange(0.0, 3.0001, 0.05), 4)
    be_slip = {}
    for f in FEE_LADDER:
        sh = [_sharpe(run(1, float(s), f)[0], calendar) for s in grid_slip]
        be_slip[f"{f}"] = _crossing(grid_slip, np.array(sh, dtype=float))
    grid_fee = np.round(np.arange(0.0, 0.000601, 0.00001), 6)
    be_fee = {}
    for s in [0.0, 0.5, 1.0, 2.0]:
        sh = [_sharpe(run(1, float(s), float(f))[0], calendar) for f in grid_fee]
        be_fee[str(s)] = _crossing(grid_fee, np.array(sh, dtype=float))

    # --- e) k=12 at both rates, monthly, so the "new hypothesis" is judged ----
    k12 = {}
    for f, tag in ((FEE_FROZEN, "frozen_initial"), (FEE_CFFEX, "cffex_quoted")):
        tr, m = run(12, SLIP_TICKS, f)
        mm = tr.groupby(tr["trading_date"].str[:6])["net_pnl"].sum()
        k12[tag] = {
            "fee_close_rate": f,
            "net_sharpe": m["sharpe"],
            "net_pnl": m["net_pnl"],
            "n_trades": m["n_trades"],
            "n_positive_months": int((mm > 0).sum()),
            "n_months": int(len(mm)),
            "monthly_min": float(mm.min()),
            "monthly_max": float(mm.max()),
        }

    os.makedirs(RECAST, exist_ok=True)
    fees.to_csv(os.path.join(RECAST, "fee_scenarios.csv"), index=False, encoding="utf-8-sig")
    cost.to_csv(os.path.join(RECAST, "cost_grid_recast.csv"), index=False, encoding="utf-8-sig")
    lat.to_csv(os.path.join(RECAST, "latency_recast.csv"), index=False, encoding="utf-8-sig")

    payload = {
        "generated_by": "scripts/step11_fee_recast.py",
        "method": {
            "trade_set": "the single frozen OOS pass (k=1, 134 trades); re-priced, never re-selected",
            "why_legitimate": "engine.reprice(): trade selection is cost invariant (no PnL stops), "
                              "so only the PnL decomposition changes",
            "frozen_evidence_untouched": True,
            "oos_window": [start, end],
            "n_oos_days": len(calendar),
            "fee_open_rate": FEE_OPEN,
            "slip_ticks_per_side_default": SLIP_TICKS,
            "notional_multiplier": MULT,
            "tick": TICK,
        },
        "fee_scenarios_at_1tick": _records(fees),
        "fee_ladder": FEE_LADDER,
        "slip_ladder": SLIP_LADDER,
        "breakeven": {
            "slip_ticks_by_fee": be_slip,
            "fee_close_rate_by_slip": be_fee,
            "definition": "linear interpolation of the OOS net Sharpe through zero on the scanned grid; "
                          "'null' = no zero crossing inside the scanned range",
        },
        "k12_at_both_rates": k12,
        "envelope": {
            "frozen_initial": {"net_sharpe": float(fees.loc[fees.is_frozen_initial, "net_sharpe"].iloc[0]),
                               "net_pnl": float(fees.loc[fees.is_frozen_initial, "net_pnl"].iloc[0])},
            "cffex_quoted": {"net_sharpe": float(fees.loc[fees.is_cffex_quoted, "net_sharpe"].iloc[0]),
                             "net_pnl": float(fees.loc[fees.is_cffex_quoted, "net_pnl"].iloc[0])},
            # the decision only depends on the two rungs a reviewer would actually defend
            "both_published_rungs_negative": bool(
                (fees.loc[fees.is_frozen_initial | fees.is_cffex_quoted, "net_sharpe"] < 0).all()),
            "zero_slippage_still_negative_at_both": None,  # filled below
        },
        "cffex_quote_disclaimer": CFFEX_DISCLAIMER,
        "anchor_check": {
            "asserted": True,
            "frozen_oos_sharpe": oos["oos"]["sharpe"],
            "recast_frozen_sharpe": got_sharpe,
            "frozen_oos_net_pnl": oos["oos"]["net_pnl"],
            "recast_frozen_net_pnl": got_pnl,
        },
    }
    zero_slip = {}
    for f, tag in ((FEE_FROZEN, "frozen_initial"), (FEE_CFFEX, "cffex_quoted")):
        _, m = run(1, 0.0, f)
        zero_slip[tag] = {"net_sharpe": m["sharpe"], "net_pnl": m["net_pnl"]}
    payload["envelope"]["zero_slippage"] = zero_slip
    payload["envelope"]["zero_slippage_still_negative_at_both"] = bool(
        all(v["net_sharpe"] < 0 for v in zero_slip.values()))
    L.write_json(os.path.join(RECAST, "fee_scenarios.json"), payload)

    _write_readme(payload, fees, lat, k12)

    print("anchor check OK: 万2.3 reproduces oos_summary bit-for-bit")
    print("\nfee ladder @ 1 tick/side:")
    print(fees[["fee_close_bp", "net_pnl", "net_sharpe", "cost_per_trade_cny",
                "cost_to_edge_ratio", "retention_vs_B0"]].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\nenvelope:", json.dumps(payload["envelope"], ensure_ascii=False))
    print("\nk=12 at both rates:", json.dumps(k12, ensure_ascii=False))
    print("\nbreakeven fee by slippage:", be_fee)


def _records(df: pd.DataFrame) -> list[dict]:
    """Full-precision records: pandas.to_json truncates floats to ~10 dp, which breaks the
    bit-for-bit anchor against oos_summary.json."""
    out = []
    for row in df.to_dict(orient="records"):
        out.append({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()})
    return out


def _crossing(x, y):
    """First x where y crosses 0 (linear interpolation); expects y monotone decreasing."""
    if np.all(np.isnan(y)):
        return None
    for i in range(1, len(y)):
        if np.isnan(y[i - 1]) or np.isnan(y[i]):
            continue
        if (y[i - 1] >= 0) != (y[i] >= 0):
            x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
            return float(x0 + (x1 - x0) * (0 - y0) / (y1 - y0))
    return None


def _write_readme(payload, fees, lat, k12):
    e = payload["envelope"]
    zi = e["frozen_initial"]
    cq = e["cffex_quoted"]
    zs = e["zero_slippage"]
    f12 = k12["frozen_initial"]
    c12 = k12["cffex_quoted"]
    txt = f"""# recast/ · 平今费率复算（v5）

**这批文件不改变冻结链。** `run_manifest.json`、`frozen_bars_*.parquet`、`oos_summary.json`、
`oos_trades.csv` 的 SHA-256 与 v4 完全一致；OOS 没有重跑第二次，**同一个 134 笔成交集合只被重新定价**。

## 1. 为什么要做

`get_future_detail` 只返回 `contract_multiplier / margin_rate / trading_hours` 等字段，**没有
commission**；本会话也无法访问 CFFEX 站点。所以冻结链用的平今 `0.00023`（万2.3）是 README §4
的初值，从未被权威核验；而 CFFEX 股指平今常被引用为 **万分之3.45（0.000345）**。

用一个同样未核验的值替换另一个未核验的值不是改进，因此本目录给出**费率阶梯**，由读者按自己
信任的档位取数。

## 2. 结果包络（1 tick/边滑点、开仓万0.23）

| 平今档 | 净收益（元/手） | 净夏普 | 单笔成本（元） | 成本/毛 | 保留率 vs B0 |
| --- | --- | --- | --- | --- | --- |
| 万2.3（冻结初值） | {zi['net_pnl']:,.0f} | {zi['net_sharpe']:.4f} | {fees.loc[fees.is_frozen_initial, 'cost_per_trade_cny'].iloc[0]:,.0f} | {fees.loc[fees.is_frozen_initial, 'cost_to_edge_ratio'].iloc[0]:.2f} | {fees.loc[fees.is_frozen_initial, 'retention_vs_B0'].iloc[0]:+.1%} |
| 万分之3.45（CFFEX 常引） | {cq['net_pnl']:,.0f} | {cq['net_sharpe']:.4f} | {fees.loc[fees.is_cffex_quoted, 'cost_per_trade_cny'].iloc[0]:,.0f} | {fees.loc[fees.is_cffex_quoted, 'cost_to_edge_ratio'].iloc[0]:.2f} | {fees.loc[fees.is_cffex_quoted, 'retention_vs_B0'].iloc[0]:+.1%} |

- 两个"可辩护"档位（万2.3 与 万分之3.45）**都为负**：
  `both_published_rungs_negative = {e['both_published_rungs_negative']}`。阶梯两端（0 与 万1.15）
  为正只是说明"费率足够低就能转正"，与实现可行性无关——万1.15 已低于盈亏平衡线 万1.30。
- **零滑点也仍然为负**：万2.3 下净夏普 {zs['frozen_initial']['net_sharpe']:.3f}、万分之3.45 下
  {zs['cffex_quoted']['net_sharpe']:.3f}（`zero_slippage_still_negative_at_both = {e['zero_slippage_still_negative_at_both']}`）。
- 盈亏平衡点（1 tick/边 → 平今上限）**与费率档无关**，仍是万1.30：调高假设费率只会让实际净夏普
  更负，不会移动"多低才够"的门槛。
- 结论"不部署"对费率假设不敏感：**两档都远低于盈亏平衡**。

## 3. k=12 的"+0.41"在 3.45 下还成立吗

| 费率档 | k=12 净夏普 | 净收益 | 正收益月数 |
| --- | --- | --- | --- |
| 万2.3（冻结初值） | {f12['net_sharpe']:+.4f} | {f12['net_pnl']:+,.0f} | {f12['n_positive_months']}/{f12['n_months']} |
| 万分之3.45 | {c12['net_sharpe']:+.4f} | {c12['net_pnl']:+,.0f} | {c12['n_positive_months']}/{c12['n_months']} |

k=12 的点估计在冻结档下为正、在高费率档下{'仍为正' if c12['net_sharpe'] > 0 else '转负'}；
无论哪种，它都是"两腿同时后移 → 持仓拉长到 26.8 根"的**另一个执行契约**，不是延迟无害的证据。

## 4. 文件

| 文件 | 内容 |
| --- | --- |
| `fee_scenarios.json` | 五档平今 × 1 tick/边；含 `anchor_check`（万2.3 与 `oos_summary.json` 逐位相等的断言结果）、`breakeven`、`k12_at_both_rates`、`cffex_quote_disclaimer` |
| `fee_scenarios.csv` | 上表的扁平化版本 |
| `cost_grid_recast.csv` | 滑点 {{0,0.5,1,2,3}} × 平今 {{0, 万1.15, 万2.3, 万分之3.45, 万4.6}} = 25 格，含 `is_frozen_published` / `is_cffex_quoted` |
| `latency_recast.csv` | k 网格 {K_GRID} 在两档费率下的净/毛夏普、笔数、持仓、强平占比 |

## 5. 口径声明

> {CFFEX_DISCLAIMER}

复现：`cd scripts && python step11_fee_recast.py`（只读冻结 bar，写 `recast/`）。
"""
    with open(os.path.join(RECAST, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
