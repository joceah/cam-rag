# Round 2：CAM-RAG 全局 Top-K 预算修复后的同 50 题重跑

记录日期：2026-12-04。仅重跑 CondAmbigQA 的 CAM-RAG，使用与 [Round 1](D:/cam-rag/docs/result_round_1.md) 完全相同的 50 题开发清单。抽取、溯因和最终生成均重新调用模型，未重放旧响应；其他方法未重跑，G-eval 未执行。

## 1. 设置与方法变更

| 项目 | 本轮设置 |
| --- | --- |
| 固定题号 | [configs/validation_condambigqa_50.json](D:/cam-rag/configs/validation_condambigqa_50.json)，train，seed=42 |
| 生成模型 / endpoint | `Qwen/Qwen3-8B` / `http://127.0.0.1:18524/v1` |
| Top-M / Top-K / max_depth | `20` / `5` / `2` |
| BGE | `BAAI/bge-base-en-v1.5`，revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| 生成设置 | `temperature=0`，`disable_thinking=true`，最终 `max_tokens=2048` |
| CAM 配置 | [configs/cam_rag.json](D:/cam-rag/configs/cam_rag.json)，与 Round 1 保存的 `cam_settings` 完全一致 |
| CAM Prompt | `global-budget-anchor-round-robin-evidence-pool-v7` |
| 引用解析补充规则 | `explicit-evidence-pool-passage-aliases-v1` |

分裂后按叶内 Claim 局部权重累加段落得分，同分按 BGE 检索分排序；按叶总权重先保留每叶第一篇，再逐轮各补一篇未选原文，全局去重后严格不超过 Top-K。共享锚点只占一个名额，候选不足不回填；叶数超过 K 时先按叶总权重保留前 K 叶。Prompt 的原文池只贴一次，分支仅列条件与 `[Pi]` 索引；未分裂行为保留。

## 2. 指标对比

以下均为现有 token-overlap proxy，单位为百分数，变化单位为百分点并按未舍入值计算；两轮均为 50 题、0 个输出解析错误。本轮主表使用证据池引用别名映射后的离线评分。

| 指标 | Round 1 | Round 2 | 变化 |
| --- | ---: | ---: | ---: |
| 答案 F1 | 23.49 | 23.57 | +0.08 |
| 条件 F1 | 9.81 | 9.54 | −0.28 |
| 联合 F1 | 3.59 | 3.46 | −0.14 |
| 引用精确率 | 36.89 | 36.96 | +0.06 |

第 451 题的原始模型响应使用 `P1/P2/P3/P5`，对应本题证据池中的 `Fragment 1/2/3/5`。原解析器将这 4 条有效池内索引记为无效引用，因此原始生成汇总中的引用精确率为 **35.62**。已为 CAM 分裂路径显式建立 `Pi`、`[Pi]` 到 `Fragment i` 的映射，仅映射已选证据；其他方法和未分裂路径不启用此映射。离线重新解析同一批最终响应后，只有第 451 题的引用与引用评分变化，答案、条件、联合分数均不变；无额外模型调用，原始生成文件完整保留。

这是完整流程重跑，并非固定旧 Claim 和树的单因素消融。本轮分裂题从 11 道变为 10 道：原第 178、501 题未再分裂，新增第 1827 题分裂。生成输出、分裂结果及执行环境也有变化，因此不能将全部指标差异归因于全局预算修复。

## 3. 最终生成 Top-K 核对

| 检查项 | Round 1 | Round 2 |
| --- | ---: | ---: |
| 最终原文数范围 | 5–11 | **全部为 5** |
| 最终原文数均值 | 5.76 | **5.00** |
| 超过 Top-K=5 的题数 | 10/50 | **0/50** |
| 分裂题数 | 11 | 10 |
| 分裂叶分支总数 | 32 | 32 |

已逐题读取实际 `cam_trace.calls[stage=tree_generation].prompt`，核对 50/50 个最终 Prompt 的原文块数与 `evidence_ids` 一致、全局去重后均为 5 篇、每篇原文仅列一次。10 道分裂题的 32 个叶分支均保留其叶内最高分锚点，分支索引与已选原文逐一对应；40 道未分裂题仍采用 Dense Top-K。

此预算检查针对最终回答生成。候选抽取仍按 Top-M=20、每批 10 篇执行；顶层 `prompt` 汇集多个阶段，不应用其全部原文条数代替最终生成上下文条数。

## 4. 结果路径与验证

- [原始运行配置](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/generation/run.json)、[原始预测与全部阶段 Prompt/响应](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/generation/predictions.jsonl)、[原解析器汇总](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/generation/summary.json)。
- [引用映射后的预测与逐题指标](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/evaluation/predictions.jsonl)、[主表指标汇总](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/evaluation/summary.json)、[离线解析来源及唯一变更题记录](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/evaluation/run.json)。
- [50 题最终 Prompt 预算核对](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/budget_check.json)、[新旧指标及运行参数对比](D:/cam-rag/results/cam_global_budget_dev50_qwen3_8b_20261204/comparison.json)。

题号与原清单、Round 1 完全一致，无遗漏或重复；50 题均完成最终生成，无最终截断。当前 69 项检查通过，覆盖分支保底、轮询、共享去重、不足预算、超预算叶截断和显式引用别名。

本机使用 CPU 版 PyTorch 2.14.0，BGE 固定 checkpoint 不变；Round 1 CAM 使用 CUDA/PyTorch 2.10.0。首段单 worker 完成 19 题后中断，随后双 worker 续跑至 40 题，再因远端关闭连接中断；最后启用已有的 1 次连接重试补齐 10 题。三个执行段均保存在原始 `run.json`，已保存的成功题未重跑。中断时未保存的阶段请求不在最终预测的调用用量中。
