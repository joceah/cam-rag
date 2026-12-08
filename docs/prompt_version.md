# 各方法与数据集的 Prompt 版本

更新日期：2026-12-08。以当前代码为准，排除 ConditionalQA；覆盖主线 CondAmbigQA、FaithEval-Inconsistent，并补列已有的 FaithEval 其他子集及 SituatedQA。ASQA 目前尚无独立数据适配和专用 Prompt 分支。

此前开发集的所有方法均使用 `Qwen/Qwen3-8B`，不是不同方法更换不同模型。所有调用共享 system 提示：`You are an AI assistant who answers questions based on given context.`；下述差异来自方法及任务的 user Prompt。

## 1. 当前版本标记

| 范围 | 代码中的版本标记 |
| --- | --- |
| 全局 `prompt_version` | `conditionalqa-extra-premise-citations-v3` |
| CoN / Astute / Faithful 的 `baseline_protocol_version` | `paper-inference-json-first-object-v3` |
| CAM Claim 抽取的 `cam_claim_prompt_version` | `sentence-id-local-condition-v2` |
| CAM 最终生成的 `cam_prompt_version` | `complete-path-anchor-residual-claim-index-v10` |
| CAM 分裂引用的 `cam_citation_policy` | `grounded-claim-path-index-selected-passage-aliases-v2` |
| CAM 联合溯因的 `cam_abduction_prompt_version` | `joint-local-condition-contrast-v6` |

全局标签的名字不表示其他数据集也使用该数据集的模板。Flat、MMR、Condition-First 没有独立的 Prompt 版本常量；CAM 三阶段独立版本见上表；论文基线标签是共享协议版本，不能理解为三种方法使用相同模板。

## 2. 各方法 Prompt 的主要内容

| 方法 | 阶段与提示内容 | 主要输出 |
| --- | --- | --- |
| Flat | 单阶段：给出问题与检索原文，直接依据证据回答；具体格式由数据集决定。 | `answers` 或 `answer` |
| MMR | 与 Flat 完全相同的模板；区别在检索出的文档及其顺序，不增加“多样性推理”指令。 | 同 Flat |
| Condition-First | 单阶段：先识别适用条件/情境，再给出各条件对应答案与引用；部分任务另要求最终短答案。 | `conditions`，部分任务另有 `answer` |
| Chain-of-Note（prompting） | 单阶段：按文档原顺序逐篇写阅读笔记，判断相关性与可靠性，再综合回答；无相关证据时允许调用模型知识。每篇必须有一条笔记。 | 先 `notes[{fragment,note}]`，再接任务答案 |
| Astute RAG | 先仅凭模型知识写至多一段背景，不知道则明确说明；再将模型记忆与外部证据按来源区分，合并一致信息、分开冲突信息，给各组候选答案与置信度后选择最终答案。当前开发集迭代数为 1，即两阶段；更多迭代会增加整合阶段。 | 最终先 `groups[{summary,sources,answer,confidence}]`，再接任务答案 |
| FaithfulRAG | 四阶段：自知识梳理 → 约 100 词背景 → 提取原子事实 → 使用对齐原文片段及完整原文进行事实核对、补足与回答。事实到原文的向量对齐不调用 LLM。 | 中间 `facts`；最终先 `reason`，再接任务答案 |
| CAM-RAG | 分批联合抽取局部条件、候选答案、陈述和原文句ID；对代表已有条件、答案与证据联合对比归纳 Conditional/Noise；最后结合原文与条件树生成。聚类、仲裁、MDL 建树和路由本身不是生成 Prompt。 | 抽取：按原片段 ID 返回 `condition/answer/statement/sentence_ids/satisfies_all_constraints/constraint_violation`；溯因：`clusters/relations`；最终格式见下表 |

CoN、Astute、Faithful 的方法指令跨数据集复用，最后通过 `answer_contract()` 加入任务规则和答案字段。引用使用原始 `Fragment X` 编号；模型记忆不能作为外部文档引用。

## 3. 数据集带来的格式与规则差异

| 数据集 | Flat / MMR | Condition-First | CAM-RAG 最终生成 | CoN / Astute / Faithful 最终生成 |
| --- | --- | --- | --- | --- |
| CondAmbigQA | 官方无条件模板：最多 3 个简短答案及来源引用，输出 `answers[{answer,citations}]`。 | 官方条件模板：最多 3 个有原文依据的条件，各给详细答案与引用，输出 `conditions[{condition,answer,citations}]`。 | 基础模板同 Condition-First；分裂时使用全局 `<=top_k` 篇原文的证据池及分支索引。 | 各自的中间字段，加最多 3 个简短答案 `answers[{answer,citations}]`；未知时 `answers: []`。 |
| FaithEval-Inconsistent | `answer`；证据冲突或存在多个答案时必须为精确的 `conflict`。 | 先输出 `conditions[{condition,answer,citations}]`，再输出遵循同一规则的最终 `answer`。 | 使用任务原生 `answer`，不套 Condition-First 的 `conditions` 输出；分裂时强调树路径不能覆盖 `conflict` 规则。 | 各自的中间字段，加遵循同一规则的 `answer`。 |
| FaithEval-Unanswerable | 上下文没有答案时，精确输出 `answer: "unknown"`。 | 先条件，再给最终 `answer`，同样要求 `unknown`。 | 原生 `answer` 与 `unknown` 规则。 | 各自的中间字段，加 `answer` 与 `unknown` 规则。 |
| FaithEval-Counterfactual | 即使上下文与常识冲突也按上下文回答，输出 `answer`。 | 同一证据优先规则，先条件，再给最终 `answer`。 | 原生 `answer`，证据优先，并明确保留题目要求的选项标签。 | 各自的中间字段，加 `answer`；明确保留要求的选项标签。 |
| SituatedQA（geo / temp） | 遵守问题给定地点或日期，输出一个短 `answer`。 | 先识别适用情境，输出 `conditions` 及最终短 `answer`。 | 基础模板同 Condition-First；分裂时使用证据池与路由叶分支索引。 | 各自的中间字段，加符合指定地点/日期的短 `answer`。 |

CAM 的附加指令：分裂时将答案绑定到条件分支和其引用原文，合并重复解释，不强制每个叶节点各生成一个答案；未分裂时不附分支索引。仅在分裂且 `unresolved_noise` 非空时追加未解决冲突信号，FaithEval-Inconsistent 进一步明确最终答案应为 `conflict`。上述数据集上 CAM 没有强制单独的 `reasoning` 字段。

分裂后优先保留支持完整路径的锚点原文，其余合法叶内证据与 residual 按原有 source/retrieval 分数竞争剩余全局 Top-K；Claim 不跨分支共享权重。原文按原候选检索顺序只贴一次。分支索引包含条件、候选答案及原始支撑句的 sentence ID，residual 索引不补写无法认证的条件。未分裂严格恢复 Dense Top-K 与标准 CF，不转发树或冲突信号。

CAM 分裂时通过显式 `citation_aliases` 兼容模型输出的池内 `Pi` / `[Pi]` 引用，仅映射到对应的 `Fragment i`，不接受池外编号。其他方法及未分裂路径的引用解析不变。当前对象解析器版本仍为 `first-complete-json-object-v2`，引用别名规则单独记录。

当前联合归纳 v6 的簇字段为 `cluster_id/claim_id/condition`，关系字段为 `a/b/is_conflict/relation/reason`。代表输入新增局部 `condition`，允许有原文依据的规范化与消歧，不从不同答案凭空反推条件；空局部条件不是硬性否决。最终证据由 Claim ID 恢复，Gate B 与冲突仲裁未改；没有新增 LLM 阶段或独立语义核验。Oracle 与 NoTree 使用独立诊断脚本，不是默认 Prompt 分支。

## 4. 与已保存 Round 1 实验的版本区别

| 范围 | Round 1 保存的标签 | 当前代码 |
| --- | --- | --- |
| 两组实验的全局 `prompt_version` | `explicit-empty-object-v2` | 上表全局 v3 标签 |
| 两组实验的论文基线协议 | `paper-inference-json-v1` | `paper-inference-json-first-object-v3` |
| CondAmbigQA 的 CAM 最终生成 | `single-call-support-spans-strict-unsplit-cf-v2` | CAM v10 |
| FaithEval-Inconsistent 的 CAM 最终生成 | `single-call-native-task-unresolved-noise-v3` | CAM v10 |

已保存的 Round 1–3 使用联合溯因 `single-call-top4-joint-explicit-json-booleans-v2`；当前采用局部条件抽取 v2、证据对比归纳 v6 与最终生成 v10。历史结果与路径见 [result_round_1.md](D:/cam-rag/docs/core_results/result_round_1.md) 及后续轮次；历史运行时的实际 Prompt 以保存的 `prompt` 和阶段 `calls[].prompt` 为准。这些历史指标不能视为当前 v2/v6/v10 的成绩，当前对照与消融另存于独立 results 目录。

v7 已使用同一 Qwen3-8B endpoint 完整重跑 CondAmbigQA 同一 50 题，实际最终上下文均为 5 篇。第 451 题的 Pi 引用按显式映射离线修正，未重新生成；原始生成与修正后评分分别保存，详见 [result_round_2.md](D:/cam-rag/docs/core_results/result_round_2.md)。

## 5. 代码位置

- [cam_rag/client.py](D:/cam-rag/cam_rag/client.py:25)：公共 system Prompt；[cam_rag/run.py](D:/cam-rag/cam_rag/run.py:187)：写入运行版本标签。
- [cam_rag/prompts.py](D:/cam-rag/cam_rag/prompts.py:10)、[cam_rag/official_prompts.py](D:/cam-rag/cam_rag/official_prompts.py:7)：Flat、MMR、Condition-First 的数据集模板。
- [cam_rag/baselines/prompts.py](D:/cam-rag/cam_rag/baselines/prompts.py:22)、[cam_rag/baselines/pipeline.py](D:/cam-rag/cam_rag/baselines/pipeline.py:74)：论文基线的任务契约、阶段模板与调用顺序。
- [cam_rag/method/claims.py](D:/cam-rag/cam_rag/method/claims.py:19)、[cam_rag/method/abduction.py](D:/cam-rag/cam_rag/method/abduction.py:43)、[cam_rag/method/generation.py](D:/cam-rag/cam_rag/method/generation.py:15)：CAM 的抽取、联合溯因及最终生成。
