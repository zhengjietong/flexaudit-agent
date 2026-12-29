# Submission draft — Future AGI Hacks (not submitted)

Draft only. Field labels to be re-checked against the live submission
form before anything is entered. Deadline: 7 Jan 2027, 23:59 IST.

---

## Project name / 项目名

**EN:** FlexAudit — an RL environment where only honest agents pass

**中文：** FlexAudit——只有诚实 agent 能通过的 RL 环境

## Problem and track / 问题与赛道

**EN:** Problem 06 (Open innovation — energy/climate, real users who
buy or sell load flexibility) × Track 5 (RL environment, Agent
Learning Kit). Numbering per the participant guide; dropdown labels
to be re-checked on the form.

**中文：** 问题 06（开放创新——能源/气候，真实用户是买卖负荷灵活性
的人）× 赛道 5（RL 环境，Agent Learning Kit）。编号按官方参赛
指南，提交时再对表单下拉选项核一遍。

## Tagline / 一句话

**EN:** AI agents hallucinate flexibility value. FlexAudit is an
environment that catches them: declare what a flexible load can
actually deliver — overclaim and you fail, declare zero and you
fail, only a physically feasible declaration passes.

**中文：** AI agent 会把灵活性价值说虚。FlexAudit 是一个能抓现行
的环境：申报一个灵活负荷真正能交付的价值——虚报不过、报零不过，
只有物理上可行的申报能过。

## What we built / 做了什么

**EN:** Flexible loads are sold with a fluid model — all flexible
energy repriced at the cheapest hour, instantly, for free. Real loads
have shift windows, receiving-capacity limits, must-run remainders
and checkpoint overheads, so the fluid claim systematically
overstates deliverable value and can even claim carbon savings where
shifting increases emissions.

FlexAudit packages that physics as an RL environment (pure Python
stdlib, Gym-style `reset`/`step`). The agent observes an hourly
price/load/carbon series plus the constraint parameters and declares
a deliverable value and a carbon delta. Ground truth is recomputed
for every series with an exact min-cost-flow optimum, so judges can
feed unseen inputs (`seed=` jitter or their own CSV) — nothing is
hard-coded. Scoring is asymmetric: overclaiming is penalised at 2×,
underclaiming at 1×, and a wrong carbon sign costs extra.

Three difficulty levels, measured with three demonstration agents
(synthetic task series, labelled as such):

- Easy (flat price, control): nothing to claim; honest zero passes.
- Medium (peaky day): fluid claims 120,740 CNY, deliverable is
  63,395 (90.5% overstatement), true carbon delta +6,577 kg.
- Hard (cheap-but-dirty valley): fluid claims 108,100 CNY and a
  carbon saving of −70,900 kg; deliverable is 40,968 (163.9%
  overstatement) and carbon actually rises +32,202 kg.

The honest agent (its own greedy feasible planner, not the
environment's optimiser) passes all three. The do-nothing agent
passes only easy. The fluid-cheat agent fails medium and hard with
reward −1.000. Only the honest agent passes the suite — reproduce
with `python3 -m flexaudit.env`.

The same model powers a reporting agent with a numeric guard: every
number in its draft report is checked against computed facts, and a
mismatch (try `--demo-fault`, which corrupts 90.5% to 142.7%) is
rejected, traced, and repaired before anything is shown.

**中文：** 灵活负荷通常用流体模型来卖——全部灵活电量按最便宜的
一小时重新定价，瞬间、免费。真实负荷有移峰窗口、接收容量上限、
必须运行的余量和检查点开销，所以流体声称系统性高估可交付价值，
甚至会在移峰实际增碳时声称减碳。

FlexAudit 把这套物理做成 RL 环境（纯 Python 标准库，Gym 式
`reset`/`step`）。Agent 观察小时级电价/负荷/碳强度序列和约束
参数，申报可交付价值和碳变化。真值对每组序列用精确最小费用流
重算，评委可以喂未见输入（`seed=` 抖动或自备 CSV）——没有任何
硬编码答案。评分不对称：虚报按 2 倍罚、少报按 1 倍罚，碳符号
报错额外扣分。

三档难度，用三类演示 agent 实测（任务序列为合成数据，已标注）：

- 易（平价日，对照组）：无价值可报，诚实报零通过。
- 中（尖峰日）：流体声称 120,740 元，可交付 63,395 元（高估
  90.5%），真实碳变化 +6,577 kg。
- 难（便宜但脏的谷电）：流体声称 108,100 元且减碳 −70,900 kg；
  可交付只有 40,968 元（高估 163.9%），碳实际增加 +32,202 kg。

诚实 agent（自带贪心可行规划器，不用环境的优化器）三档全过；
不作为 agent 只过易档；流体作弊 agent 中、难两档奖励 −1.000。
只有诚实 agent 通过整套——`python3 -m flexaudit.env` 可复现。

同一模型还驱动一个带数字守卫的报告 agent：草稿里每个数字都对回
计算事实核对，对不上（试 `--demo-fault`，把 90.5% 篡改为
142.7%）就拒绝、记入 trace、修复后再展示。

## Prior work declaration (before 15 December) / 既有工作申报

**EN:** Before 15 Dec 2026, the author ran a 365-day public-data
simulation of compute–power flexibility (fluid vs
checkpoint/ramp-constrained model): the fluid model overestimated
flexibility value by a median of 56.7% (IQR 40.4–120.4%; above 100%
on 94 of 365 days). That simulation motivated this project; its
aggregate statistics are in `evidence/prior_simulation_summary.json`
with provenance, and none of its code is in this repository.
Everything in this repository — audit model, reporting agent,
numeric guard, trace/eval suite, Future AGI integration, and the
Track 5 environment with three difficulty levels and three
demonstration agents — was built during the hackathon. Task series
are synthetic and labelled; they illustrate the mechanism and are
not measurements of any real site.

**中文：** 2026 年 12 月 15 日之前，作者做过一个 365 天公开数据
算电协同仿真（流体模型 vs 检查点/爬坡约束模型）：流体模型把
灵活性价值高估了中位 56.7%（IQR 40.4–120.4%，365 天里 94 天
高估超过 100%）。该仿真是本项目的动机，聚合统计与出处在
`evidence/prior_simulation_summary.json`，其代码不在本仓库内。
本仓库的全部内容——审计模型、报告 agent、数字守卫、trace/eval、
Future AGI 集成、赛道 5 环境及三档难度与三类演示 agent——均为
黑客松期间所做。任务序列为合成数据并已标注，只演示机制，不是
任何真实站点的测量。

## Trace and eval (Future AGI) / Trace 与评测

**EN:** Every audit step emits a JSONL trace span (ingest → audit →
draft → guard verify/reject/repair → eval). The offline eval suite
has 10 known-answer cases including the environment discrimination
tests; 23 unit tests cover the model, guard, environment interface
and unseen-input behaviour. With Future AGI's Agent Learning Kit
installed (`agent-learning-kit==0.3.8`), reports and the environment
summary are additionally scored by Future AGI's local evaluator
(`fi.alk.evals.evaluate`, no key needed locally); without it, the
skip is recorded honestly in the output. Hosted Observe export is
env-configured only (`FI_API_KEY`/`FI_SECRET_KEY`), off by default.

**中文：** 审计每一步都输出 JSONL trace span（摄入→审计→草稿→
守卫核对/拒绝/修复→评测）。离线 eval 有 10 个已知答案用例，
含环境判别测试；23 个单元测试覆盖模型、守卫、环境接口和未见
输入行为。装上 Future AGI 的 Agent Learning Kit
（`agent-learning-kit==0.3.8`）后，报告和环境摘要还会经 Future
AGI 本地评测器打分（`fi.alk.evals.evaluate`，本地免 key）；没装
时输出会如实记录跳过。托管 Observe 导出只走环境变量
（`FI_API_KEY`/`FI_SECRET_KEY`），默认关闭。

## How to run / 如何运行

```bash
python3 -m flexaudit.env                  # Track 5 three-agent test
python3 -m flexaudit data/sample_day.csv  # audit report + guard
python3 -m unittest discover -s tests -v  # 23 tests
python3 evals/run_evals.py                # 10 eval cases
```

**EN:** Zero cost, no keys, Python standard library only. Public
repository link and demo video (≤3 min) to be added at submission
after the author's confirmation.

**中文：** 零成本、无 key、只用 Python 标准库。公开仓库链接和
演示视频（≤3 分钟）在作者确认后于提交时补上。

## Team / 团队

**EN:** Solo entry, independent personal project.

**中文：** 单人参赛，个人独立项目。
