# StockBench+ 规范

在 StockBench（Chen et al., 2025）基础上做的改进版。任务设定和原版保持一致：20 只道琼斯大盘股，只做多，每日决策，初始资金 $100k。改动集中在**数据正确性、交易现实性、统计严谨性和可比性**四个方面。

## 1. 相对原版的改动

| # | 问题（原版） | StockBench+ 的做法 | 证据 / 位置 |
|---|---|---|---|
| 1 | 基本面是一次性快照：AAPL 在 120 天里有 119 天 P/E = 37.67，市值是常数，可能包含交易日之后才发布的财报（look-ahead） | **SEC EDGAR XBRL**，严格按 `filed < 决策日` 截断；用 4 个季度合计计算 EPS 和营收（TTM），Q4 = 年报数 − 前三季。AAPL 在 2025-05-02 财报发布后的下一个交易日才更新 | `sbplus/data.py::fundamentals_asof` |
| 2 | 股息率单位错（AAPL 显示 41.2） | 过去 12 个月除息日 < 决策日的股息 ÷ 前收盘价 | 同上 |
| 3 | SPY 只缓存 14 天，相对 SPY 的指标（Sharpe/IR/α）只基于 4 天计算 | 主基准改为**等权 buy-and-hold**（总收益口径），SPY 完整下载作为参考 | `metrics.py::ew_buy_and_hold` |
| 4 | 只有一个窗口（2025/3–6，含关税冲击），而且早于多数模型的知识截止日期 | **两个窗口**：`orig`（2025-03-03 → 06-30，83 天，用于和原文对比）和 `fresh`（2026-07-01 → 10-30，86 天，晚于模型截止日期） | `configs/benchmark.yaml` |
| 5 | 论文主实验不计成本 | 单边 **10 bps**；同时记录 gross 和 net 两条 NAV，报告成本拖累和换手率 | `env.py::Book` |
| 6 | 只看累计收益，没有统计检验 | 单 seed、**temperature 0**（降低采样方差），加上按天做的 stationary bootstrap 配对检验（vs EW-B&H，以及框架之间两两比较）；主要证据看决策层指标 | `metrics.py::paired_test` |
| 7 | 只有组合层指标 | **决策层指标**：每个 (股票, 日) 的方向信号对次日开盘→开盘收益的截面 IC 和 hit rate，样本量从 83 提高到 20×83 | `metrics.py::decision_metrics` |
| 8 | 数据访问没有约束 | 所有数据只能经由 `PITView` 获取，每次返回都断言时间戳 < 决策日；每天把实际看到的最大时间戳写进日志，并有单元测试 | `env.py::PITView`、`tests/` |
| 9 | 不报推理成本 | 每个 run 记录 token、调用次数、延迟（以及美元，需在 config 填入单价）；LLM 响应按内容寻址缓存，可以零成本复现 | `llm.py` |
| 10a | 环境细节 | 目标权重按**扣除本次交易成本后**的组合价值计算；现金不足时按比例缩减买单，**不允许借钱**（审计脚本 `analysis/audit.py` 逐笔核对）；用 Polygon（上游数据）交叉核对 Yahoo 收盘价，20 只股票里 19 只完全一致。HON 有恒定 +1.17% 的偏差：Yahoo 事后按 2025-10 的分拆调整了历史价格。收益率不受影响，但这说明**必须冻结快照**，否则以后重建的数据会带入未来的公司行动 | `env.py::Book.rebalance`、`analysis/audit.py` |
| 10 | 新闻缓存有缺口（每只股票 54–91/120 天有新闻） | 在 manifest 中报告覆盖率；`fresh` 窗口用 Finnhub 按周重新抓取 | `manifest.json` |

## 2. 时间线约定（决策日 t）

```
 t-1 收盘前的所有价格 ┐
 t 之前发布的新闻     ├─> agent 观察 ──> 在 t 开盘价成交（扣 10bps）──> 按 t 收盘价记 NAV
 t 之前提交的财报     ┘
```
- 账务使用总收益调整价（股息再投资），agent 看到的是原始价格。
- 动作是目标权重：每只股票 ∈ [0, 0.20]，总和 ≤ 1，剩下的是现金；`HOLD` 表示不动。

## 3. 指标

| 层面 | 指标 |
|---|---|
| 组合（net 和 gross）| 累计收益、相对 EW-B&H 的超额、Sharpe、Sortino、最大回撤、IR |
| 交易 | 日均换手、成本拖累、交易次数、交易天数占比、平均现金比例 |
| 决策 | 截面 Spearman IC（均值和 t 值）、去市场后的 hit rate |
| 统计 | 对日收益差做 stationary bootstrap（块长 5，5000 次），得到 95% CI 和 p 值；IC 的 t 值基于 83 个截面 |
| 效率 | token、调用次数、延迟、美元 |

## 4. 参考结果（`orig` 窗口，非 LLM 基线）

| Agent | 累计收益 | 超额 vs EW | 最大回撤 | 日均换手 |
|---|---|---|---|---|
| Cash | 0.00% | −0.93% | 0 | 0 |
| EW buy-and-hold | +0.93% | 0 | −12.7% | — |
| 20 日动量 top-5 | +4.35% | +3.42% | −13.7% | 0.158 |
| Random（seed 0/1/2）| +2.34 / +4.17 / +4.44% | +1.40 / +3.24 / +3.50% | ≈ −12 ~ −13% | ≈ 0.10 |

> **随机 agent 在 3 个 seed 上全部跑赢 buy-and-hold；开发阶段 L1（temperature 0.7）的 3 个 seed 超额从 −2.77% 到 +2.12% 不等。** 这说明在 4 个月的窗口里，单次运行的累计收益差异很大一部分是噪声。本项目只跑单 seed，所以组合层面的差距要结合 bootstrap 检验和决策层 IC 来解读，不能单看累计收益。这一条可以写进 limitations，也可以作为 motivating finding。

## 5. 框架阶梯（所有 LLM 框架都用同一个 `PITView`、同一组输入字段、同样的撮合和成本）

| 级别 | 实现 | 每天 LLM 调用 | 说明 |
|---|---|---|---|
| B0 | `b0_cash / b0_ew_bh / b0_momentum / b0_random` | 0 | 非 LLM 基线 |
| L1 | `l1_single` | 1 | 一次调用看到全部信息，直接输出目标权重 |
| L2 | `l2_react` | ≈3（≤8 步）| 起始只给组合和一行价格摘要；通过工具 `get_price_details / get_fundamentals / get_news` 自己决定看什么，最后调用 `submit_decisions` |
| L3 | `l3_multi` | 7 | TradingAgents 式：基本面、新闻、技术三个分析师（各自只看一类数据）→ 多空辩论 → PM → 风控审核 |
| L4 | `l4_ours` | 1（每 5 天另加 1 次反思）| **LLM 只出判断，仓位交给规则**：5 日跑赢概率加置信度 → EMA 平滑 → 围绕等权倾斜，倾斜强度由技能门控决定（已兑现预测的 IC，带先验收缩）→ 固定 95% 仓位 → 不交易带 → 反思记忆 |

L4 的每个组件都可以通过 `--agent-args` 关掉做消融：`{"gate": false}`、`{"ema": false}`、`{"band": 0}`、`{"memory": false}`。

## 6. 使用

```bash
.venv/bin/python -m sbplus.build --window orig                 # 构建快照（价格、SEC 财报、新闻）
FINNHUB_API_KEY=... .venv/bin/python -m sbplus.build --window fresh
.venv/bin/python -m sbplus.run --window orig --agent b0_ew_bh
.venv/bin/python -m sbplus.run --window orig --agent l1_single --model deepseek-chat --seed 0 [--max-days 10]
.venv/bin/python -m sbplus.report --window orig                # 汇总表和检验
.venv/bin/python -m pytest -q tests                            # 防泄漏和账务测试
```

新增一个框架：在 `sbplus/agents/` 写一个类，实现 `act(view, portfolio) -> decision`，然后注册到 `REGISTRY` / `LLM_AGENTS`。`view` 提供 `price_features / price_history / fundamentals / news` 四个接口，它们本身就可以直接作为 L2 ReAct 的工具。
