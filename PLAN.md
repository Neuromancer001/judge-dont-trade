# CMU 11-768 AI Agents — Final Project 计划

> 方向：LLM Agent 金融交易 / 股票预测
> 底座 benchmark：StockBench（[论文](https://arxiv.org/abs/2510.02209) · [项目主页](https://stockbench.github.io) · 代码 github.com/ChenYXxxx/stockbench）
> 写于 2026-11-23

---

## 0. 时间线（今天 11/23，非常紧）

| 日期 | 节点 |
|---|---|
| 11/23–11/24 | 跑通 StockBench 原版，确认数据管线能否扩展到新时间窗 |
| 11/25–11/27 | 在**同一个 harness** 里实现 L1–L4 各级 agent；5 只股票 × 20 天小规模 pilot |
| 11/28–11/30 | 正式实验 + 统计分析 + 失败案例 |
| 12/1 或 12/3 | **Poster**（按分到的场次；必须全员到场）|
| 12/4 23:59 | **Report 截止**（ACL 格式，6–9 页；late day 最多到 12/7，之后不收）|

Project Hours（11/5）已过。现实可用时间约 8 天到 poster、11 天到最终报告，所以范围必须收窄：**2 个模型 × 5 种框架 × 2 个时间窗**，不要再加。

---

## 1. 研究问题

**在模型固定的前提下，agent 框架本身（从一次 API 调用到多智能体）能否在真实交易回测中带来稳定、统计显著的收益？收益来自哪里？**

做这个题有两个理由：
1. StockBench 原文的结论是：大多数 LLM agent 跑不赢等权 buy-and-hold，静态金融知识好也不代表会交易。但它比的主要是**不同模型**，基本没有比**不同框架**。
2. TradingAgents、FinMem 这类框架论文各自用自己的数据、时间窗和指标，彼此之间无法公平比较。

我们的贡献 = **受控对比**（同模型、同数据、同 harness）+ **更严谨的 benchmark 协议** + **我们自己的框架**。

---

## 2. 对 benchmark 的改进（"StockBench+"）

原版 StockBench 的几个问题，每一条都可以作为我们 bench 的改进点：

| 原版问题 | 我们的改进 |
|---|---|
| 只有一个窗口（2025/3/3–6/30，82 个交易日），而这段时间正好赶上 4 月关税暴跌和反弹，结论容易被单一市场状态主导 | 保留原窗口以便对比，**另加一个 2026 年的新窗口**，时间放在所用模型的知识截止日期之后，避免泄漏 |
| 不计交易成本和滑点（论文 limitations 里自己承认了） | 加 **10 bps 单边成本**，同时报告成本前和成本后的结果，并统计换手率 |
| 82 天的组合收益方差很大，几个点的差距可能只是噪声 | **多 seed**（≥3，temperature > 0）+ 对日收益差做 **block bootstrap** 置信区间 / 检验 |
| 只看组合层面指标 | 增加**决策层指标**：每个 (股票, 日) 信号对次日收益的方向准确率和 IC。样本量从 82 增加到 20×82，统计功效高得多 |
| 不报成本 | 报告每个框架的 **token 和美元成本、延迟**，做性价比的 Pareto 图 |

> 第一件要确认的事：StockBench 的数据（新闻、基本面）是打包的快照还是通过 API 拉取的。如果新窗口的新闻拿不到，就用 Finnhub 或 Polygon 免费层取新闻、yfinance 取价格，基本面用季报发布日作为 point-in-time 的截断。

---

## 3. 框架阶梯（核心实验）

所有框架共享同样的 observation（价格、新闻、基本面、持仓）、同样的动作空间（BUY / SELL / HOLD + 目标仓位）和同样的执行与记账逻辑。**唯一变量是框架。**

| 级别 | 名称 | 说明 |
|---|---|---|
| B0 | 非 LLM 基线 | 等权 buy-and-hold；简单 20 日动量。**必须有**，原文的主要发现就是 LLM 跑不赢它 |
| L1 | Single-call | 把所有信息塞进一个 prompt，一次调用输出全部决策（≈ StockBench 默认设置）|
| L2 | ReAct + Tools | agent 按需调用 `get_news / get_fundamentals / get_price_history / get_portfolio`，自己决定看什么 |
| L3 | 现有多智能体 | TradingAgents 风格的轻量复现：基本面、新闻、技术面分析师 → 多空辩论 → 交易员 → 风控。**在我们的 harness 里重写**，不直接用原 repo，以保证可比 |
| L4 | **Ours** | 见下 |

### L4 我们的框架（建议方向，可在 pilot 后调整）

**假设：LLM 交易失败的主因不是"看不懂信息"，而是决策噪声大，表现为过度交易、对单条新闻反应过度、仓位随意。**

据此设计 **"Calibrated Analyst + Deterministic PM"**：
1. **分析师（LLM）**只输出结构化、带概率的判断：`P(未来 5 日跑赢基准)`、置信度和关键证据，不直接下单。
2. **组合经理（规则/优化器）**把概率映射为仓位：对概率做校准，低置信时弃权，单票设上限，换手设预算。
3. **反思记忆**：每周回看已兑现的预测，把"哪类信号最近被证伪"写进记忆，供下周分析师参考（FinMem 风格，但只保存可验证的预测误差）。

这样每个组件都可以单独做 ablation（去掉校准 / 去掉换手预算 / 去掉记忆），实验就有了"收益从哪里来"的分析，不只是一个总分。

**如果 L4 也跑不赢 buy-and-hold**，那就是一个合格的 negative result。课程明确说做得仔细的 negative result 也能拿好分，重点放在分析各框架**为什么**失败。

---

## 4. 模型与预算

- **2 个模型**：一个便宜的闭源模型加一个开源模型（例如 Qwen / DeepSeek），用来检验框架效应能否跨模型复现。模型知识截止日期必须早于新窗口。
- 调用量粗估（每个 run）：
  - L1：约 82 次调用
  - L2：约 82 × 3–6 次
  - L3/L4：约 82 × 20 只股票 × 4 个角色 ≈ 6.5k 次。这是大头。**省钱做法：分析师按天批处理（一次调用分析多只股票），或者把股票池缩到 10 只**
- 总 run 数 = 2 模型 × 5 框架 × 2 窗口 × 3 seed = 60 个。先用 pilot 实测单个 run 的 token 数，再决定是否删减。
- 所有 LLM 响应按 `(model, framework, date, prompt_hash)` 缓存，重跑和分析都不再花钱。

---

## 5. 评测指标

- 组合层：累计收益、超额收益（vs 等权 B&H）、最大回撤、Sortino、Sharpe、换手率、成本后收益
- 决策层：方向准确率、IC（Spearman）、校准误差 ECE（仅 L4）
- 效率：每个 run 的 token 数、美元成本、平均延迟
- 统计：每个指标给出 mean ± std（跨 seed），并用 block bootstrap 给出 95% CI

---

## 6. 分析与图表（poster 和 report 共用）

1. 主表：框架 × 模型 × 窗口 → 收益 / 回撤 / Sortino / 成本
2. 净值曲线：每个窗口一张，所有框架叠在一起，含 B&H
3. 成本–收益 Pareto 图：x 轴 $/run，y 轴超额收益
4. L4 ablation 表
5. 失败案例（定性分析）：过度交易、新闻过度反应、辩论中的从众、幻觉出的财务数字。每类给 1–2 个具体例子
6. 新旧窗口对比：同一个框架在原窗口和新窗口上表现差距大不大，作为数据泄漏的间接证据

---

## 7. 目录结构（建议）

```
cmu Agent Project/
├── PLAN.md
├── stockbench/          # 上游 repo（git clone，不改或少改）
├── harness/             # 统一的 env / observation / 执行 / 记账 / 成本
├── agents/              # b0_baselines, l1_single, l2_react, l3_multi, l4_ours
├── data/                # 新窗口的数据快照（point-in-time）
├── runs/                # 缓存的 LLM 响应 + 每个 run 的日志
├── analysis/            # 指标、bootstrap、画图 notebook
├── poster/
└── report/              # ACL LaTeX 模板
```

---

## 8. 分工（按 3 人举例）

| 成员 | 负责 |
|---|---|
| A | harness + 数据管线（新窗口、成本模型、缓存）+ B0/L1 |
| B | L2 ReAct + L3 多智能体复现 |
| C | L4 + ablation + 统计分析 / 画图 |
| 全员 | poster、report 各自写负责的部分；Intro / Related Work 由一人统稿 |

---

## 9. 相关工作（report 要写的）

- **Benchmark**：StockBench (2025)、LiveTradeBench (UIUC, 2025, 实盘)、InvestorBench、FinBen
- **框架**：TradingAgents（多角色辩论）、FinMem（分层记忆）、FinAgent（多模态 + 反思）、FinCon
- **通用 agent**：ReAct、Reflexion

---

## 10. 下一步（马上做）

1. `git clone` StockBench，跑通原版 L1 基线，复现论文表中的一行
2. 确认数据来源，以及能否扩展到 2026 新窗口
3. 选定 2 个模型，跑 pilot，实测成本
4. 写 harness 统一接口后，L2/L3/L4 并行开发
