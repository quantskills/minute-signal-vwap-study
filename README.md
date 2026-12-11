<!-- LIANGSHUYUAN:BADGE:START -->
<div align="center">

[![量枢院](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2&message=Quant+Pivot+Academy&color=0f172a&style=for-the-badge)](https://lsy.quant789.com/)
[![期次](https://img.shields.io/static/v1?label=%E6%9C%9F%E6%AC%A1&message=%E9%87%8F%E6%9E%A2%E9%99%A2%E5%9B%9B%E6%9C%9F&color=0e6ba8&style=for-the-badge)](https://github.com/quantskills/LiangShuYuan)
[![成员](https://img.shields.io/static/v1?label=%E9%87%8F%E6%9E%A2%E9%99%A2%E6%88%90%E5%91%98&message=%E6%98%93%E6%96%8B&color=d97706&style=for-the-badge)](https://lsy.quant789.com/honors)

**🏛️ 量枢院（Quant Pivot Academy）共创成果** · **量枢院四期（2026年11月）** · 编号 `LSY04-Q3` · 作者：**易斋**

量枢院是 PandaAI 生态中的 AI 量化研究共建社区 · [🏛️ 量枢院官网](https://lsy.quant789.com/) · [🏆 公开荣誉榜](https://lsy.quant789.com/honors) · [📚 全部往期成果](https://github.com/quantskills/LiangShuYuan) · [🌐 三平台策略展厅](https://quantskills.github.io/LiangShuYuan/)

</div>

---
<!-- LIANGSHUYUAN:BADGE:END -->

# LSY04-Q3 分钟级日内信号在延迟和成本后还能保留多少价值 · 数据说明

量枢院四期 LSY04-Q3（难度 D=0.9）。运行平台 QuantStudio。假设选型：**VWAP 偏离均值回归**。标的：**IM（中证1000股指期货）为主 + AG（白银，稳健性对照）**。

## 1. 四项核心完成条件（交付物与之对应）

| 条件 | 交付物 |
| --- | --- |
| 冻结信号 | run_manifest.json（参数 + 数据 SHA-256，OOS 前冻结） |
| 样本外净收益 | oos_summary（净值/净夏普/回撤/交易数，分月表） |
| 延迟/成本曲线 | latency_curve、cost_curve（含盈亏平衡点与价值保留率） |
| 失效条件 | failure_regimes（regime 分组 + 停用条件句） |

价值验收：相对冻结基线（见 §5）说明改变了什么交易/研究决策、作用多大、适用边界。可靠负结果同样可验收，如实报告。

## 2. data/ 目录（IM 1 分钟线，来自 PandaData get_future_min 本地拉取）

- 51 个月度 parquet：IM_1m_202207.parquet ~ IM_1m_202609.parquet（IM 上市日 2022-07-22 起）
- 列：symbol(IM2609.CFE), date(20260901), amount, close, datetime(bar 起始时刻), dominant_id, exchange(CFE), high, low, minute, open, open_interest, trading_code, trading_date, turnover, underlying_symbol, volume
- **主力过滤（重要）**：IM 月度文件每月含多个合约（如 2026-09 同时有 IM2609 与 IM2612），`dominant_id` 列是合约根代码（IM2609）而非主力标记，`symbol==dominant_id` 会得到 0 行；**必须用 data/dominant.parquet（date → 主力 symbol 映射，1018 个交易日）按 date 关联后过滤 `symbol == 映射值`**（已验证 2025-09 得 240 根/日）
- audit_report.json：既有覆盖审计（0 缺日、33 次主力切换及跳空记录），可作为先验证据，但本次仍需按 skill-intraday-data-quality-auditor 口径重做完整审计
- 交易时段（CFFEX，纯日盘，无夜盘）：09:30-11:30, 13:00-15:00；bar 起始时刻 09:31 ~ 11:30、13:01 ~ 15:00，主力合约每交易日 240 根
- 价格单位：指数点；volume：手；amount：成交额（元）。IM 合约乘数 200 元/点，故 amount/volume/200 应≈成交均价（步骤内验证）

AG 稳健性对照数据：`../AG成本校准研究/data/AG_1m_*.parquet`（61 个月度文件，2021-09 ~ 2026-10，列结构相同），只读引用，不复制。AG 月度文件内本身只含当月主力合约一个 symbol，无需过滤（其 dominant_id 列同样是根代码 AG2512，不是标记）。

## 3. 信号契约（VWAP 偏离均值回归，初值如下，入场/出场阈值与趋势 guard 允许在 IS 内小矩阵调参后冻结）

> **与参考技能的差异（v6，2026-11-04）**：官方 referenceLinks 中的 `skill-microstructure-vwap-deviation` 有两个 profile。本项目与它的 **standalone 基线**在阈值（θ 2.0/0.5 初值、冻结后 2.5/0.25）、执行时序（signal at t → fill at open(t+1)）、乘数/tick/费率、尾盘 guard 上一致；但与它的 **formal optimized** 相比有两点不同：① 窗口是**单一 30 根**，不是「60 分钟核心 + 30 分钟局部确认」；② 未使用 SSQuant formal runner（`ssquant` 未安装、`AccountBridge` 为外部私有模块）。§14 已按 60+30 实测该差异：毛收益 −161,960 元/手、净夏普 −2.600，且 60 根窗口的 118 根预热会把上午时段整体排除。逐条对账见报告 §13。

- VWAP：按 trading_date 分组、滚动 30 根 bar。优先用真实成交额口径 VWAP = Σ(amount)/Σ(volume)/200（先与 close 交叉验证量纲，相对误差 <1% 才可用；否则退回 Σ(typical_price×volume)/Σ(volume)，typical_price=(high+low+close)/3）。选择结果写入 manifest
- 偏离 z_t = (close_t − VWAP_t) / rolling_std(close_t − VWAP_t, 30)，窗口内只用 t 及更早 bar
- 入场：z > +θ_in 开空；z < −θ_in 开多（θ_in 初值 2.0）。出场：|z| ≤ θ_out 平仓（θ_out 初值 0.5）
- 趋势 guard（因果口径，IS 内可开关）：过去 30 根 bar 收盘对时间 OLS 斜率的 |t 值| > 3 时不开新仓
- 尾盘 guard：14:30 后不新开仓；所有持仓在交易日最后一根 bar 收盘强平（纯日内，不过夜）
- 状态重置：VWAP/σ/趋势状态按 trading_date 重置，绝不跨交易日携带（AG 夜盘并入次日 trading_date）
- **执行：bar t 收盘出信号 → bar t+1 开盘价成交（k=1 基线）**；延迟 k = 信号在 t+k 开盘成交；k=0（同 bar 收盘成交）为不可实现的理想上界，仅作衰减参照并全程标注
- 仓位：固定 1 手，不加仓不减仓；双向对称

## 4. IM 合约与成本参数（会话内对照中金所公示核验后冻结，不以本表为准）

| 参数 | 初值（skill 执行契约口径） | 备注 |
| --- | --- | --- |
| 合约乘数 | 200 元/点 | 1 tick = 0.2 点 = 40 元/手 |
| 保证金 | 12% | 不影响 1 手 PnL，仅报告资金占用 |
| 开仓费率 | 0.000023 | 按成交金额，单边 |
| 平昨费率 | 0.000023 | 本策略纯日内，实际不产生 |
| **平今费率** | 0.00023 | **日内策略主导成本项，用 get_future_detail 核验中金所公示值；成本曲线以此为主维度** |
| 滑点 | 1 tick/边（不利方向） | 成本曲线扫 0~3 tick |

> **平今费率说明（v5，2026-11-04）**：上表 0.00023（万2.3）是**初值**；`get_future_detail` 无 commission 字段、本会话也无法访问 CFFEX 站点，因此该值**从未被核验**。CFFEX 股指平今常被引用为**万分之3.45（0.000345）**。v5 不替换该假设（用另一个未核验值替换不构成改进），而是给出五档费率阶梯与包络：万2.3 档净夏普 −0.293、万分之3.45 档 −0.633，**两档都为负、零滑点下仍为负**，且盈亏平衡线（≤万1.30）与费率档无关。详见报告 §5.3/§8.4/§8.5 与 `recast/`。

## 5. 冻结基线定义（价值验收的参照系）

- **B0 理想执行上界**：k=0 同 bar 收盘成交 + 零成本。不可实现，仅用于计算「价值保留率 = (k=1 开盘成交 + 公示成本) 的 OOS 净夏普 ÷ B0 夏普」
- **B1 成本现实性锚**：AG 成本校准研究的校准成本模型（Roll 隐含半价差 + 费率情景，冻结基线 2 tick=30 元/手）。AG 对照实验直接复用其成本区间
- **保留率口径**：价值保留率为点估计；报告 §8.3 附配对 bootstrap 95%CI（全部跨 0），不作严格分解。

## 6. 样本划分（冻结）

- IS（调参窗口）：2022-08-01 ~ 2025-09-30
- Embargo：IS 结束后 10 个交易日不交易
- OOS（单次通过）：IS 结束后第 11 个交易日起（约 2025-10 下旬）~ 2026-09-30，两个标的用同一日历窗口
- OOS 用冻结参数跑且只跑一次；跑 OOS 前必须先展示完整成本表并把参数写入 run_manifest.json
- IS 选参附加门槛：交易数 ≥ 200（**2026-10-26 互审修订补记**；门槛以 `run_manifest.json` 的 `is_selection_rule` 为准，`frozen_at` = 2026-10-25T05:49:05Z 早于 OOS 产物；无法证明其在 IS 网格运行前已预注册，见复审 S3-4。来源与影响见报告 §6.1）。

## 7. 需要产出（保存到本目录）

报告.md、key_numbers.json、audit_im.json、audit_ag.json、frozen_bars_im.parquet + dataset_manifest.json（SHA-256）、run_manifest.json、oos_summary.csv、latency_curve_im.csv、latency_curve_ag.csv、cost_curve_im.csv + 热力图、failure_regimes.csv、proxy_signal_comparison.csv。

## 8. 范围边界（明确不做 / 明确不说）

- 分钟成交量代理指标（如 flow_imbalance = Σ((close−low)/(high−low)−0.5)×2×vol / Σvol）一律称为**「分钟成交量代理」**，不得称为订单流失衡 / OFI
- OFI 升阶版本需要真实盘口/L2 或逐笔数据：本地已核查无期货与 A 股盘口数据（仅可转债 2026-09-08 单日逐笔，不足以支撑 OFI 统计），**本期不立项**，核查证据写入报告附录
- 不开发执行调度/算法（Q16 范围）；不做盘口微观结构建模
- 1 手固定仓位结论不代表真实大单市场冲击；结论限于 CFFEX/SHFE 公示费率与模拟成交口径
