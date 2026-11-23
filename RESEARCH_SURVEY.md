# 金融 Agent 相关工作调研与项目方向建议（2026-11-23）

目标：找到**评测方法可靠**、能展示**框架差异**、并且能在剩下约 10 天内完成的方向。

## 1. 相关工作一览

| 方向 | 代表工作 | 任务 | 评测方法 | 统计功效 / 泄漏控制 | 和我们的关系 |
|---|---|---|---|---|---|
| **回测交易 benchmark** | StockBench (2510.02209)、InvestorBench | 每日买卖 | 累计收益、Sortino、回撤 | **低**：单窗口约 80 天；多数早于模型截止日期 | 我们的出发点；我们已证明它的问题（基本面快照泄漏、无检验、单 run 方差大）|
| **实盘交易 arena** | DeepFund (NeurIPS 25 D&B)、Agent Market Arena (2510.11695)、LiveTradeBench (2511.03628) | 实时交易 | 实盘收益 | 无泄漏，但功效同样低、无法复现 | AMA 发现**"框架决定行为模式，骨干模型影响较小"**，和我们的发现一致 |
| **泄漏 / 前视偏差** | Profit Mirage (2510.07920)、Look-Ahead-Bench (2601.13770) | 检测 LLM 是否"记住"行情 | 越过截止日期后 Sharpe 的衰减 | 关注点正是泄漏 | Profit Mirage：TradingAgents 越过截止日期后 Sharpe 衰减 55.68%。我们的 fresh 窗口和匿名化实验正好对应 |
| **框架评测方法论** | Toward Reliable Evaluation of Financial MAS (2603.27539, PAKDD-W 26) | 综述 | 提出 "Coordination Primacy Hypothesis"（多智能体协调比模型规模更重要）和最低评测标准 | 纯理论，**没有实证** | **我们可以直接实证检验这个假设**（L1 → L3 阶梯 + 两个模型）|
| **SEC 文件研究 agent** | Vals Finance Agent (2508.00828)、FinToolBench (2603.08262)、SECQUE | 分析师式问答，带工具（EDGAR、搜索）| LLM 裁判按评分细则打分 | 题量 537；用 2024 年后的文件 | 评测依赖 LLM 裁判，成本高（每题约 $1）；和交易关系弱 |
| **财报方向 / 盈利惊喜预测** | Kim, Muhn, Nikolaev「Financial Statement Analysis with LLMs」(2407.17866，**v3 已撤回待核查**)、FinCall-Surprise (ACL 26) | 根据匿名财报预测下期盈利升降 | 准确率 / AUC / F1 | **高**：S&P 500 × 多个季度可得数千个样本；匿名化 + 截止日期之后的季度可控制泄漏 | 能直接复用我们的 SEC EDGAR 管线；原论文撤回，独立复现有价值 |
| **事件预测** | ForecastBench (ICLR 25)、2507.04562 | 概率预测 | Brier 分数 | 中到高 | 与金融关系较弱 |

## 2. 我们已有的、与这些工作直接对应的证据

1. **StockBench 的评测问题**：基本面是一次性快照（存在前视泄漏）；SPY 数据不全；单 run 结果方差大（同一配置三个 seed 的超额从 −2.8% 到 +2.1%）；83 天要显著需要 13–20% 的超额。
2. **框架改变的是行为，不是预测能力**：L2 换手最高、L3 平均一半现金、L4 接近等权；去掉动量后，所有框架的 IC 都 ≈ 0。这与 AMA 的发现一致，也是对 "Coordination Primacy Hypothesis" 的反证。
3. **信息消融**：只看基本面时 IC5 = +0.073，加上价格和新闻后消失。
4. **记忆对照（新）**：只给比率时，带代码 IC5 = 0.055，**匿名后 0.058**，几乎相同 → 基本面信号不是靠认出公司。
5. **条件 IC**：财报窗口内信号较强，一般新闻事件上 LLM 判断反向（过度反应）。

## 3. 方向建议

### 推荐：主线不变，叙事升级，再加一个高功效任务
**题目方向**：*"Do agent frameworks add skill in financial prediction? A controlled, leakage-aware evaluation"*

- **任务 1（已有）：StockBench+ 交易。** 叙事从"我们的 agent 赚更多钱"改为"**如何正确评测交易 agent，以及框架到底改变了什么**"。贡献包括：泄漏修复、信号层面的评测、信息消融、匿名化对照，以及对 Coordination Primacy Hypothesis 的实证检验。
- **任务 2（新增，约 1.5 天）：财报方向预测（EarningsBench-lite）。**
  - 数据：用我们已有的 EDGAR 管线，抽取约 100–200 家大公司 × 8–12 个季度的标准化、匿名化财报，**样本量从 83 天提升到上千个**。
  - 标签：下一季度 EPS 相对去年同期上升还是下降（来自后续的 XBRL 申报，客观、不需要 LLM 裁判）。
  - 泄漏控制：按时间分为"模型截止之前"和"截止之后（2026 年申报）"，加上匿名化。
  - 对比：同样的框架阶梯——单次调用、CoT、带计算工具的 ReAct、多智能体（分析师 + 辩论）、我们的结构化做法——以及逻辑回归 / 朴素"盈利延续"基线。
  - 指标：准确率、AUC、Brier（校准）、每样本成本；用 bootstrap 给出置信区间。

**为什么推荐这样做**：任务 2 有足够的统计功效，能真正分辨框架之间的差异，正好弥补交易任务功效低的问题。两个任务可以共用同一套 agent 框架代码和数据管线。而且 Kim et al. 的论文已撤回，独立复现本身就有价值。

### 备选
- **只做交易任务**：最稳，但最终结论主要是"框架之间没有显著差异"，偏负面。
- **Vals Finance Agent**：评测依赖 LLM 裁判、成本高，题目很难和我们已有的工作衔接。

## 参考
- StockBench: https://arxiv.org/abs/2510.02209
- Agent Market Arena: https://arxiv.org/abs/2510.11695
- DeepFund: https://arxiv.org/abs/2505.11065
- LiveTradeBench: https://arxiv.org/abs/2511.03628
- Profit Mirage: https://arxiv.org/abs/2510.07920
- Look-Ahead-Bench: https://arxiv.org/abs/2601.13770
- Toward Reliable Evaluation of Financial MAS: https://arxiv.org/abs/2603.27539
- Finance Agent Benchmark: https://arxiv.org/abs/2508.00828
- FinToolBench: https://arxiv.org/abs/2603.08262
- Financial Statement Analysis with LLMs（已撤回）: https://arxiv.org/abs/2407.17866v3
- FinCall-Surprise: https://arxiv.org/abs/2510.03965
- ForecastBench: https://arxiv.org/abs/2409.19839
