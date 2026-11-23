# 环境与配置状态（2026-11-23）

## ✅ 已完成
- `.venv`（Python 3.11）：依赖见 `requirements.txt`，精确版本见 `requirements.lock`
- **StockBench+ harness**（`sbplus/`），规范见 [BENCHMARK.md](BENCHMARK.md)：
  - `data.py`：价格（Yahoo）、财报（SEC EDGAR，point-in-time）、新闻（上游缓存或 Finnhub），产出冻结快照
  - `env.py`：防泄漏的 `PITView` + 撮合/记账（开盘成交、10bps、gross/net 双 NAV）
  - `metrics.py`：组合、决策（IC）、bootstrap 检验
  - `llm.py`：OpenAI 兼容客户端，带磁盘缓存和 token 统计
  - `agents/`：B0（cash / EW-B&H / momentum / random）、L1 single-call
  - `run.py` / `report.py` / `build.py`
- 快照：`data/snapshots/orig` 和 `data/snapshots/fresh`（新闻来自 Finnhub）
- `tests/`：5 个测试通过（防泄漏、财报时间、账务、成本、仓位上限）
- API key 放在项目根目录的 `.env`（已 gitignore），`sbplus` 启动时自动加载；模板见 `.env.example`
- 模型：Model 1 = `deepseek-chat`（实际服务的是 deepseek-flash / V4-Flash，非思考模式）；
  Model 2 = `deepseek-v4-pro`（思考模式）。两者用同一个 DeepSeek key。
  DeepSeek 没有公布知识截止日期（模型自称 "June 2024"，不可信）。V4 于 2026-04-24 发布，所以预训练数据应早于 fresh 窗口（2026-07 起）。
  但 orig 窗口（2025）**很可能在训练数据里**，这一点要写进论文的 limitations，也可以作为一个分析点：两个窗口上的表现差异。
- Git：本地仓库，上游 StockBench 作为 submodule

## 第一个完整结果（orig 窗口，L1 + deepseek-chat，seed 0）
累计收益 −1.83%；**相对 EW-B&H 超额 −2.77%**（bootstrap p = 0.57，不显著）；最大回撤 −11.9%；
88% 的交易日都在交易，成本拖累 0.81%；IC = 0.021（t = 0.56）。80 万输入 + 8.4 万输出 token。

## 🙋 仍需你做的事
1. **填入模型单价**：在 `configs/benchmark.yaml` 填 `price_in` / `price_out`（USD / 1M tokens）
2. **建 GitHub 远程仓库并邀请队友**（见对话里的说明）

---

# StockBench 原版复现记录

## 环境

```bash
cd "cmu Agent Project"
# 已建好：.venv（Python 3.11），依赖已装，额外 pin 了 click<8.2（typer 0.12 和 click 8.2+ 不兼容，--help 会直接崩）
cd stockbench
LLM_API_KEY="$DEEPSEEK_API_KEY" OPENAI_API_KEY="$DEEPSEEK_API_KEY" \
  ../.venv/bin/python -m stockbench.apps.run_backtest \
  --cfg ../configs/stockbench_upstream_deepseek.yaml --start 2025-03-03 --end 2025-06-30 \
  --strategy llm_decision --run-id <RUN_ID> --llm-profile deepseek-chat \
  --agent-mode dual --offline
```

- `config.yaml` 保持上游原样；`configs/stockbench_upstream_deepseek.yaml` 是我们的副本，相对原版只改了三处：
  - 新增 `deepseek-chat` profile
  - `max_tokens` 16000 → 8000（DeepSeek 输出上限是 8K）
  - 关掉 `summary_llm`
- 结果在 `stockbench/storage/reports/backtest/<RUN_ID>_<时间戳>/`

## 已验证

| Run | 窗口 | 结果 |
|---|---|---|
| SMOKE_MOCK | 2025-03-03 → 03-14 | 管线全通。注意 mock provider `none` 实际没有实现，LLM 全部失败，等于一直不交易 |
| SMOKE_DS（deepseek-chat，dual agent） | 2025-03-03 → 03-14（10 个交易日）| 跑通。21 次调用，269K 输入 + 47K 输出 token，约 3.4 分钟。累计收益 −5.6%，50 笔交易 |

**按此外推**：完整 82 天跑一次约需 2.2M 输入 + 0.4M 输出 token，串行约 28 分钟。prompt 会随历史变长，实际会略多一些。

## 离线数据覆盖

- 价格：2024-12-13 → 2025-07-31，20 只股票
- 新闻（news_by_day）：2025-01 → 2025-07
- **SPY 只缓存了 14 天**。上游输出里所有相对 SPY 的指标（sharpe、IR、alpha、beta）在 smoke run 里只基于 n=4 天计算，**不可用**（例如 sharpe = −15.3）。
  → 我们自己用 `daily_nav.parquet` 计算指标，基准改用 20 只股票的等权 buy-and-hold。

## ⚠️ 原版 benchmark 的问题（可直接写进 "StockBench+" 贡献）

1. **基本面不是 point-in-time。** `storage/cache/stock_indicators/AAPL_*.json` 共 120 天里有 119 天的 P/E 都是 37.67，market cap 也是常数。说明这些值是某一次抓取的快照，被复用到了每个交易日。`list_financials()` 没有按 `filing_date` 截断，而缓存里的季报包含 2025-08-01 才发布的 Q3 2025。因此 agent 看到的基本面可能**来自交易日之后**，存在 look-ahead 泄漏。
2. **dividend_yield 单位有误**：AAPL 显示为 41.2，实际应约为 0.4%。
3. P/E 是用单季 EPS 计算的，不是 TTM。
4. SPY 基准数据不全（见上）。
5. 新闻按 `decision_date − 1` 截断，这部分看起来是正确的，没有泄漏。

## 扩展到新窗口（2026）

上游支持在线拉取，代码路径为 `data.mode: auto`：
- **Polygon**：`/v2/aggs`（日线）、`/v2/reference/news`、`/vX/reference/financials`、dividends/splits
- **Finnhub**：新闻和指标

还需要用户自己注册并设置 `POLYGON_API_KEY` 和 `FINNHUB_API_KEY`（两家都有免费层）。我们自己的数据管线应当：
- 基本面按 `filing_date ≤ trade_date` 截断，用 TTM EPS 计算
- 新闻沿用 t−1 截断
- 把 SPY 和 20 只股票的日线一起完整拉下来
