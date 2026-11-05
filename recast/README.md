# recast/ · 平今费率复算（v5）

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
| 万2.3（冻结初值） | -20,758 | -0.2932 | 473 | 1.49 | -41.6% |
| 万分之3.45（CFFEX 常引） | -44,721 | -0.6327 | 652 | 2.05 | -89.7% |

- 两个"可辩护"档位（万2.3 与 万分之3.45）**都为负**：
  `both_published_rungs_negative = True`。阶梯两端（0 与 万1.15）
  为正只是说明"费率足够低就能转正"，与实现可行性无关——万1.15 已低于盈亏平衡线 万1.30。
- **零滑点也仍然为负**：万2.3 下净夏普 -0.142、万分之3.45 下
  -0.481（`zero_slippage_still_negative_at_both = True`）。
- 盈亏平衡点（1 tick/边 → 平今上限）**与费率档无关**，仍是万1.30：调高假设费率只会让实际净夏普
  更负，不会移动"多低才够"的门槛。
- 结论"不部署"对费率假设不敏感：**两档都远低于盈亏平衡**。

## 3. k=12 的"+0.41"在 3.45 下还成立吗

| 费率档 | k=12 净夏普 | 净收益 | 正收益月数 |
| --- | --- | --- | --- |
| 万2.3（冻结初值） | +0.4106 | +30,181 | 5/12 |
| 万分之3.45 | +0.1062 | +7,790 | 5/12 |

k=12 的点估计在冻结档下为正、在高费率档下仍为正；
无论哪种，它都是"两腿同时后移 → 持仓拉长到 26.8 根"的**另一个执行契约**，不是延迟无害的证据。

## 4. 文件

| 文件 | 内容 |
| --- | --- |
| `fee_scenarios.json` | 五档平今 × 1 tick/边；含 `anchor_check`（万2.3 与 `oos_summary.json` 逐位相等的断言结果）、`breakeven`、`k12_at_both_rates`、`cffex_quote_disclaimer` |
| `fee_scenarios.csv` | 上表的扁平化版本 |
| `cost_grid_recast.csv` | 滑点 {0,0.5,1,2,3} × 平今 {0, 万1.15, 万2.3, 万分之3.45, 万4.6} = 25 格，含 `is_frozen_published` / `is_cffex_quoted` |
| `latency_recast.csv` | k 网格 [0, 1, 2, 3, 4, 5, 6, 8, 10, 12] 在两档费率下的净/毛夏普、笔数、持仓、强平占比 |

## 5. 口径声明

> Neither 0.00023 nor 0.000345 was verified against a CFFEX publication in this session: PandaData get_future_detail exposes contract_multiplier / margin_rate / trading_hours but no commission field, and the CFFEX site was unreachable from the study host. 0.00023 is the README §4 initial value that the frozen chain used; 0.000345 is the CFFEX stock-index close-today rate as commonly quoted. Read the conclusion as an envelope over both.

复现：`cd scripts && python step11_fee_recast.py`（只读冻结 bar，写 `recast/`）。
