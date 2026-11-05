# 交付回执 · LSY04-Q3 分钟级日内信号延迟成本

**版本**：v6-redacted-20261104
**生成时间**：2026-11-05T15:44:30+00:00

## 冻结证据 SHA-256（5/5，与 v4 一致）

```
a505f62dbc5a0e954cf3a1f1f642f08c93542ae0d09b7395be6559c02e1ab301  run_manifest.json
79f6f91251d90afa198f5ae46a94980a6a5d31d07dbf740591106f4c716b797f  frozen_bars_im.parquet
fdb465ab1f49bbcb116aa750267039db671c9713ebc4d2a2898f5032d7f346ef  frozen_bars_ag.parquet
2a4caef19f0f12e1d1b4b920a4ca214f7b22b09fa9ec6f0440846df0e43d2ebb  oos_summary.json
94e8cb9a3a9c7284f457ef1510d45d07cf8a19e4d6c2883716612d153ef23d3c  oos_trades.csv
```

## 核心数字

| 项目 | 万2.3（冻结初值） | 万分之3.45（CFFEX 常引） |
| --- | --- | --- |
| OOS 净收益（元/手） | -20,758 | -44,721 |
| OOS 净夏普 | -0.2932 | -0.6327 |
| 零滑点净夏普 | -0.1417 | -0.4808 |

两档均为负 → 部署结论 **不部署**；盈亏平衡（1 tick/边）平今 ≤ 万1.30，与费率档无关。

## 平台会话（3 条，turn/end 全部 completed）

| 角色 | 会话 ID | 事件数 | 字节数 |
| --- | --- | --- | --- |
| original | `session-ae4bb426-e7dd-49ad-95ab-6fa0c94513f7` | 5254 | 1,645,718 |
| revision | `session-c198d1a8-0a4e-456e-989b-5a713d333b14` | 1020 | 348,343 |
| v4_check | `session-89c785f5-3f80-431d-b877-923107fa6c65` | 299 | 112,967 |
| v6_run | `session-64c3e12c-818b-4b5d-ad83-dec59ed615f5` | 657 | 192,007 |
| v6_run | `session-8d1d6051-5d11-45dc-826d-e24e2a73b7a1` | 746 | 235,014 |

未在平台内执行的步骤：step10_uncertainty（详见 `平台留痕.json` 的 `coverage_gaps`）。

## 自检

```
见 docs/PACKAGE_SELF_CHECK.txt
```
