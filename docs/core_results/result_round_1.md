# Round 1：50 题开发集结果记录

记录日期：2026-12-04。范围为 CondAmbigQA 和 FaithEval-Inconsistent，每个数据集 50 题、七种方法，共 700 条最终预测。仅整理已有运行产物，未重新生成或重新评分；G-eval 暂缓。

本记录采用各运行保存时的配置与结果。CondAmbigQA 纳入此前失败题补跑后的合并结果；FaithEval-Inconsistent 使用原生任务契约修复后的 CAM-RAG 结果。当前代码已改为 Prompt v7 的全局 Top-K 预算与证据池结构；下列指标仍为原始 Round 1 结果。

2026-12-04 的 CondAmbigQA 同一 50 题 CAM 单独重跑与最终 Top-K 核对另见 [result_round_2.md](D:/cam-rag/docs/result_round_2.md)，不覆盖本轮历史成绩。

## 1. 参数

### 公共参数

| 参数 | 保存的设置 |
| --- | --- |
| `pool_size` / Top-M | `20` |
| `top_k` | `5` |
| `mmr_lambda` | `0.5` |
| 检索模型 | `BAAI/bge-base-en-v1.5` |
| 检索模型 revision | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |
| 生成模型 | `Qwen/Qwen3-8B` |
| OpenAI-compatible endpoint | `http://127.0.0.1:18524/v1` |
| `disable_thinking` | `true` |
| `temperature` | `0` |
| 最终生成 `max_tokens` | `2048` |
| 截断重试策略 | `length-retry-once-frequency-penalty-0.2-v1` |
| 保存结果的解析器版本 | `whole-value-or-unambiguous-final-object-v1` |

### CAM-RAG 参数

两组运行的 `cam_settings` 相同，配置来源为 [configs/cam_rag.json](D:/cam-rag/configs/cam_rag.json)，运行时快照保存在各自的 `run.json`。

```json
{
  "claim_batch_size": 10,
  "claim_max_answers": 3,
  "claim_max_tokens": 4096,
  "soft_assignment_margin": 0.03,
  "cluster_sim_threshold": 0.85,
  "abduction_top_clusters": 4,
  "mdl_lambda": 0.1,
  "max_depth": 2,
  "noise_weight_margin": 0.1,
  "abduction_max_tokens": 768,
  "generation_max_tokens": 2048
}
```

| 数据集 | 已保存的 CAM Prompt 版本 | 检索设备 / workers |
| --- | --- | --- |
| CondAmbigQA | `single-call-support-spans-strict-unsplit-cf-v2` | CAM/Condition-First：`cuda / 1`；五基线初跑：`cpu / 4`；失败题补跑：`cpu / 2` |
| FaithEval-Inconsistent | `single-call-native-task-unresolved-noise-v3` | CAM 与六基线：`cpu / 2` |

### 论文基线参数

| 参数 | CondAmbigQA | FaithEval-Inconsistent |
| --- | --- | --- |
| CoN 版本 | prompting | prompting |
| `astute_iterations` | `1` | `1` |
| `astute_internal_max_tokens` | `1024` | `1024` |
| `astute_consolidation_max_tokens` | `1024` | `1024` |
| `faithful_mining_max_tokens` | 初跑与首次补跑为 `1000`；第 51、407 题最后一次补跑为 `2048` | `2048` |
| `faithful_chunk_words` | `20` | `20` |
| `faithful_fact_top_k` | `5` | `5` |
| `faithful_context_top_k` | `5` | `5` |
| Faithful 对齐模型 | `sentence-transformers/all-MiniLM-L6-v2` | 同左 |
| Faithful 对齐模型 revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 同左 |

### 已保存运行的实际文档条数

| 数据集 | 方法 | 前置 LLM 读取的外部片段数 / 题 | 最终回答的原文片段数 / 题 |
| --- | --- | --- | --- |
| CondAmbigQA | Flat、MMR、Condition-First、CoN、Astute、Faithful | `5` | `5` |
| CondAmbigQA | CAM-RAG | `20`，分两批各 `10` 条抽取 | 未分裂 39 题均为 `5`；分裂 11 题为 `5–11`；全体均值 `5.76` |
| FaithEval-Inconsistent | 全部七种方法 | `2` | `2` |

MMR 在 Top-M 候选中通过向量选择 Top-K；Faithful 的 `fact_top_k` / `context_top_k` 是内部片段对齐参数。CAM 分裂路径按每个路由叶最多 Top-K 组织原文，多叶取并集。上述条数来自保存的预测与阶段日志。

## 2. CondAmbigQA：50 题

- 原始 split：`train`，`seed=42`，均匀无放回抽样，按原输入顺序保留。
- 固定题号：[configs/validation_condambigqa_50.json](D:/cam-rag/configs/validation_condambigqa_50.json)。
- 指标沿用保存的 token-overlap proxy，以下数值均为百分数；解析/阶段失败保留在 50 题分母中并计零。

| 方法 | 题数 | 输出错误 | 答案 F1 | 条件 F1 | 联合 F1 | 引用精确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat | 50 | 0 | 16.33 | 0.00 | 0.00 | 39.00 |
| MMR | 50 | 0 | 15.66 | 0.00 | 0.00 | 38.50 |
| Chain-of-Note (prompting) | 50 | 1 | 16.96 | 0.00 | 0.00 | 42.19 |
| Astute RAG | 50 | 0 | 8.36 | 0.00 | 0.00 | 28.43 |
| FaithfulRAG | 50 | 0 | 12.06 | 0.00 | 0.00 | 42.57 |
| Condition-First | 50 | 0 | 23.35 | 8.77 | 3.20 | 35.29 |
| CAM-RAG | 50 | 0 | 23.49 | 9.81 | 3.59 | 36.89 |

五个普通/论文基线的输出契约不显式输出 `condition` 字段；表中保留原汇总的条件与联合 proxy 数值。七方法统一 G-eval 状态为待评。

### 原始片段与生成结果路径

| 内容 | 路径 / 字段 |
| --- | --- |
| 原始输入及检索片段 | [data/normalized/condambigqa/train.jsonl](D:/cam-rag/data/normalized/condambigqa/train.jsonl)：按 manifest 的 `id` 定位，`evidence[].id/title/text/source_score` 保存原始片段 |
| CAM-RAG 与 Condition-First 原始生成 | [results/cam_rag_v2_dev50_qwen3_8b_20261202/generation/predictions.jsonl](D:/cam-rag/results/cam_rag_v2_dev50_qwen3_8b_20261202/generation/predictions.jsonl) |
| 上述运行配置 | [results/cam_rag_v2_dev50_qwen3_8b_20261202/generation/run.json](D:/cam-rag/results/cam_rag_v2_dev50_qwen3_8b_20261202/generation/run.json) |
| 五基线初跑生成 | [results/full_baselines_dev50_qwen3_8b_20261202/generation/predictions.jsonl](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/generation/predictions.jsonl) |
| 五基线初跑配置 | [results/full_baselines_dev50_qwen3_8b_20261202/generation/run.json](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/generation/run.json) |
| Faithful 首次补跑，4 题 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/faithful_rag/predictions.jsonl](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/faithful_rag/predictions.jsonl)；同目录 `run.json` 为运行配置 |
| CoN 补跑，2 题 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/chain_of_note/predictions.jsonl](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/chain_of_note/predictions.jsonl)；同目录 `run.json` 为运行配置 |
| Faithful 2048-token 补跑，第 51、407 题 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/faithful_mining_2048/predictions.jsonl](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/faithful_mining_2048/predictions.jsonl)；同目录 `run.json` 为运行配置 |
| 最终七方法合并预测，350 条 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/predictions.jsonl](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/predictions.jsonl) |
| 本表指标、成本来源 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/summary.json](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/summary.json) |
| 来源配置与固定题号快照 | [results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/provenance.json](D:/cam-rag/results/full_baselines_dev50_qwen3_8b_20261202/regeneration_20261203/comparison_mining_2048/provenance.json) |

## 3. FaithEval-Inconsistent：50 题

- 原始 split：`test`，本次仅作开发验证；`seed=42`，均匀无放回抽样，按原输入顺序保留。
- 固定题号：[configs/validation_faitheval_inconsistent_50.json](D:/cam-rag/configs/validation_faitheval_inconsistent_50.json)。
- 指标沿用保存的严格/宽松关键词评分，以下数值均为百分数；解析/阶段失败保留在 50 题分母中并计零。G-eval 待评。

| 方法 | 题数 | 输出错误 | 严格关键词准确率 | 宽松关键词准确率 |
| --- | ---: | ---: | ---: | ---: |
| Flat | 50 | 0 | 22.00 | 22.00 |
| MMR | 50 | 0 | 24.00 | 24.00 |
| Chain-of-Note (prompting) | 50 | 7 | 66.00 | 66.00 |
| Astute RAG | 50 | 1 | 72.00 | 72.00 |
| FaithfulRAG | 50 | 0 | 32.00 | 32.00 |
| Condition-First | 50 | 0 | 14.00 | 14.00 |
| CAM-RAG | 50 | 0 | 68.00 | 68.00 |

### 原始片段与生成结果路径

| 内容 | 路径 / 字段 |
| --- | --- |
| 原始输入及检索片段 | [data/normalized/faitheval/inconsistent/test.jsonl](D:/cam-rag/data/normalized/faitheval/inconsistent/test.jsonl)：按 manifest 的 `id` 定位，`evidence[].id/title/text` 保存两篇原始片段 |
| CAM-RAG 原始生成 | [results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/cam/predictions.jsonl](D:/cam-rag/results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/cam/predictions.jsonl) |
| CAM-RAG 运行配置 | [results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/cam/run.json](D:/cam-rag/results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/cam/run.json) |
| 六基线原始生成，300 条 | [results/conditionalqa_faitheval_dev50_qwen3_8b_20261203/faitheval_inconsistent/baselines/predictions.jsonl](D:/cam-rag/results/conditionalqa_faitheval_dev50_qwen3_8b_20261203/faitheval_inconsistent/baselines/predictions.jsonl) |
| 六基线运行配置 | [results/conditionalqa_faitheval_dev50_qwen3_8b_20261203/faitheval_inconsistent/baselines/run.json](D:/cam-rag/results/conditionalqa_faitheval_dev50_qwen3_8b_20261203/faitheval_inconsistent/baselines/run.json) |
| 最终七方法合并预测，350 条 | [results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/predictions.jsonl](D:/cam-rag/results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/predictions.jsonl) |
| 本表指标、成本来源 | [results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/summary.json](D:/cam-rag/results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/summary.json) |
| 来源配置与固定题号快照 | [results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/provenance.json](D:/cam-rag/results/cam_native_contract_dev50_qwen3_8b_20261203/faitheval_inconsistent/comparison/provenance.json) |

## 4. 保存字段与调用用量

两组预测均可通过 `id + method` 定位。`evidence_ids` 是最终原文片段编号，映射到输入记录的 `evidence[].id`；`prompt` 保存最终实际输入，`raw_response` 保存模型原始输出，`prediction` 保存解析结果，`metrics` 保存逐题分数。

CAM 的 `cam_trace.candidate_ids` 保存候选片段编号；`cam_trace.calls[].prompt/response` 保存抽取、溯因和最终生成等阶段的实际输入输出；`cam_trace.branches` 保存路由叶的证据分配。论文基线的阶段输入输出保存在 `baseline_trace.calls`。CondAmbigQA 合并预测的 `regeneration_history` 保留被替换的失败尝试。

以下用量直接取已保存汇总，包含返回 usage 的阶段、截断重试及已纳入汇总的失败题补跑；网络超时不计入 token 用量。

| 方法 | CondAmbigQA 返回调用数 | CondAmbigQA 总 tokens | FaithEval 返回调用数 | FaithEval 总 tokens |
| --- | ---: | ---: | ---: | ---: |
| Flat | 50 | 52993 | 50 | 54379 |
| MMR | 50 | 49089 | 50 | 54394 |
| Chain-of-Note (prompting) | 52 | 65955 | 50 | 69758 |
| Astute RAG | 100 | 67794 | 100 | 77923 |
| FaithfulRAG | 220 | 188773 | 200 | 183067 |
| Condition-First | 50 | 67977 | 50 | 57834 |
| CAM-RAG | 197 | 400498 | 136 | 204357 |
