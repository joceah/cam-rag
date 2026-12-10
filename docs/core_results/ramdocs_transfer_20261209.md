# CAM-RAG 第一轮新方向迁移验证报告

日期：2026-12-09。研究依据为 [V2.3 文件](../CAM_RAG问题定义与方法定义_V2.3.md)，其正文版本标记为 V3.0。研究目标是异质证据冲突下的鲁棒 RAG：抑制错误信息及冗余噪声，同时保留合法答案分歧。本轮仅做资源复用、任务接口适配与开发诊断，没有实现新仲裁架构或优化条件树。

本轮确认了资源与迁移流程可运行，并发现原版 CAM 的仲裁链路不足：触发实际删除很少，且仲裁是否进入最终上下文依赖树的路径；历史 NoTree 没有保留排除效果。本轮结果用于决定下一轮验证重点，不能据 50 道开发题认定已建立更优的新方法，也不能把 CAM/NoTree 差异全部归因于条件树。

## 1. 现有资源与新增资源

| 资源 | 核查情况与处理 |
| --- | --- |
| CAM-RAG | 复用当前 V2 实现及 `configs/cam_rag.json`；Claim v2 / Joint Abduction v6 / 生成 v10。基础 HEAD 为 `15792dedcb756750add2b879eb082b70b5d376af`，本轮未修改抽取、聚类、权重、仲裁及分裂算法文件。 |
| 历史 NoTree | 复用 `scripts/cam_tree_ablations.py:102` 的 `select_no_tree`；按答案簇质量排序，先代表、再轮询补文档、按候选顺序输出、原文完全重复去重。 |
| 已有外部基线 | Standard/Flat、MMR、FaithfulRAG、Astute 均有本地实现；Chain-of-Note 已存在但未运行。 |
| RAMDocs | 本地原先缺失；仅新增官方 JSONL、MADAM 脚本、README 和 LICENSE，固定仓库版本 `d44454c9ebb0bf513d8236a03decc9fb58704cad`。500 题、2,766 篇文档、1,100 条原始参考答案；文档数 1–12。原文件在 `data/raw/ramdocs/`，规范化文件在 `data/normalized/ramdocs/test.jsonl`。 |
| FaithEval-Inconsistent | 直接复用本地 parquet 与规范化 test：1,500 题、3,000 个 Document 块。没有重新下载；justification 和参考答案不进入推理。 |
| 其他数据 | CondAmbigQA 2,000 题、ConditionalQA train/dev/test、SituatedQA geo/temp、FaithEval 其他子集均已存在；本轮不运行。AmbigDocs、ConfRAG 不安排正式实验。 |
| 历史实验 | 1,950 题七方法全量、固定 50 题及 21 题三环境、Oracle/NoTree 消融原位归档，见 [归档索引](legacy_condambigqa_condition_first_archive.md)。没有重跑旧任务。 |
| 本地模型与切分资源 | 复用 BGE `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`、MiniLM `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`、NLTK Punkt。全程 HF 离线，没有重复下载权重或切分资源。 |

实际 Python 为用户指定的 `D:/electric-project/.github_export/TEF-RAG/experiments/runtime/envs/baseline-suite/python.exe`（3.11.16），PyTorch 2.14.0+cu130、CUDA runtime 13.0、RTX 5070 Ti Laptop GPU。BGE 在 `cuda:0`、float32；Faithful 对齐也使用 float32。该环境缺 NLTK，最终仅隔离加载已有 Anaconda 中的 NLTK 3.9.1 纯 Python 包，未将整个旧环境加入依赖搜索路径。后续重启还发现第三方 `.pth` 覆盖包路径，使用显式进程级 `--isolated-python-path` 排除，不修改共享环境文件。三次初始化失败均发生在 LLM 调用之前。

所有实验生成统一使用 **SiliconFlow `Qwen/Qwen3.5-9B`**。密钥运行时读取 `api-key.txt`，文件已加入 Git 忽略；不保存到协议、提示或报告。统一 temperature=0、top_p=1、frequency_penalty=0、`enable_thinking=false`；截断重试沿用项目已有一次 frequency_penalty=0.2 的规则。供应商未给出可锁定的权重 revision，temperature=0 不等于跨请求逐字确定。

## 2. 官方字段、任务与评分协议

[RAMDocs 官方仓库](https://github.com/HanNight/RAMDocs)只发布 `RAMDocs_test.jsonl`，没有独立 dev。字段为 `question`、`documents[{text,type,answer}]`、`disambig_entity`、`gold_answers`、`wrong_answers`；文档类型为 correct/misinfo/noise。问题要求输出全部合法答案，同时排除错误及无关答案。`type` 和文档级 `answer` 是评测标注，不是检索分或来源可靠性先验。

[MADAM-RAG 论文 §5.1](https://arxiv.org/html/2504.13079v2)使用严格 EM：完整覆盖所有正确答案且不包含错误答案。官方仓库仅提供归一化函数和推理脚本，**没有公开完整评分/别名匹配脚本**。本报告采用其小写、去标点、去冠词、合并空格规则，实现严格答案字符串集合相等，称为“严格字符串 EM（本地实现）”；不能声称与作者未公开的匹配细节完全相同。

另报告两组合法答案 P/R/F1：严格字符串集合匹配，以及补充的答案边界匹配。后者允许 `AFL` 匹配 `Australian Rules Football (AFL)`，使用完整参考答案的词边界与一对一最大匹配；不猜测别名、不进行反向子串匹配、不调用语义裁判。此补充是在固定前两题 smoke 后、完整 50 题评分前记录的诊断规则，不是严格预注册的官方指标。长答案中的其他未标注错误不会因此被完整识别。

[FaithEval 官方 README](https://github.com/SalesforceAIResearch/FaithEval)明确规定：Inconsistent 上下文存在冲突或多个答案时报告 `conflict`。复用其严格 conflict 关键词准确率及 relaxed 关键词列表（conflict、multiple answers、disagreement、inconsistent 等），而不是普通答案召回率。本地原始字段为 qid/question/context/answers/subset/justification；只按显式 `Document:` 边界拆分两篇原文。

## 3. 冻结的实验协议与基线实现

从原生 test 500 题中以 `sorted(random.Random(42).sample(range(500), 50))` 固定抽取开发诊断题，清单为 `configs/validation_ramdocs_50.json`；没有按结果换题。50 题包含 **283 篇文档：187 correct、39 misinfo、57 noise；105 个合法答案**。其余 450 题没有运行生成实验。

| 方法 | 实际实现与上下文协议 |
| --- | --- |
| Standard RAG | 复用既有生成与解析函数；按官方原顺序拼接全部文档，不采用旧 Flat 的 Top-5 截断。 |
| MMR-RAG | 复用 `retrieval.py`；全部文档为候选，λ=0.5，K=ceil(N/2)。这是显式的半数文档筛选对照，不与全文方法混称等最终上下文预算。 |
| MADAM-RAG | 直接导入未改动的官方 `multi_agent_debate`；每文档一个代理、最多三轮、官方答案稳定性早停、聚合器。每次原生输出预算 128；仅以适配器替换 HF transport 并解析原生答案列表。共同 system message 及项目的截断重试与原脚本有差异，均计成本。 |
| FaithfulRAG | 复用本地忠实推理复现：Self-Knowledge → Self-Context → Self-Facts → MiniLM 对齐 → Self-Think。对照[官方固定版本](https://github.com/XMUDeepLIT/Faithful-RAG/tree/9181b1132f2f6548775e4f992a9a44fccdd018e9/faithfulrag)核实三步挖掘、20 词完整句分块、每事实 Top-5、合并去重全局 Top-5、最终同时读取对齐块与全部原文。沿用本地 mining=2048 配置；提示为既有重述版本、事实列表为 JSON，非官方逐字提示或原论文数值复现。 |
| Astute RAG | 复用本地 source-aware 实现，t=1：内部知识一轮，来源整合/候选置信度/最终作答一轮。直接接入全部官方文档，未增加新迭代。 |
| 原版 CAM | 每题 pool_size=top_k=N，N 为该题完整官方文档数；内部仍按 BGE 分数排序。保留原 Claim、单代表 Top-4 Joint Abduction、Noise Arbitration、MDL、锚点/residual 选择及无分裂退化路径。 |
| 历史 NoTree | 共享 CAM 的已保存前端轨迹，使用原选择器和任务适配后的既有最终提示。不消费仲裁排除集合，也不转发冲突索引；因此不是“只删除树、其余相同”的因果消融。 |

RAMDocs 50 题的 N 为 2–11，平均 5.66。全部方法共享同一候选原文集合；MMR 筛选、CAM 内部排序及 NoTree 选择是各自机制的一部分。Standard/其他论文基线最终预算 2048，Faithful mining 每阶段 2048，Astute 内部 1024；CAM 抽取/联合归纳/生成预算 4096/768/2048。MADAM 保留官方 128 预算，并未为本轮结果加长。

所有方法只能接收 `id/dataset/task/query/query_context/evidence`，每篇 evidence 仅含 id/title/text。参考答案、文档类别、文档答案、disambig_entity 和 justification 不传入推理。没有 Oracle。500 条真实输入的原文/顺序和白名单检查通过，修改标签不改变 Standard 提示；相关回归检查 44 项通过。

少数合法答案按 **correct 文档支持数的最小正值，且严格低于该题最大值** 定义，并列最少者全部计入；全体并列不计。本批共 22 题、25 个少数答案。错误采纳率为采纳的标注错误答案数/40 个不与 gold 重叠的唯一错误答案，同时报告含错误答案题目比例/50。所有指标保留全部 50 题，失败计零。

标注口径单列：#172 的 Ice hockey 同时出现在 gold/wrong，补充错误率不将其当作错误；#172/#174/#216/#379/#390 存在 gold 没有对应 correct 文档 answer 标签的情况。后者不必然是数据错误：文档可能含多个答案，但文档 answer 只标一个。未修改 gold、未删除题目，也不据此设定可达准确率上限。少数答案及证据覆盖因此是**基于发布标注的代理量**；文档标签不直接用作 Claim 真值。#101 的保留文档虽标 1987，其正文同时列出 1988，实际生成仍可恢复后者。

首次 smoke 为固定样本前两题，7×2 条结果全部保留并复用。全量开发运行发生 TPM 限流，保留首次运行原结果；独立补齐规则仅覆盖所有 HTTP429 结果及其缺失的 NoTree 下游，复用已成功阶段，模型输出格式错误不重跑。两视图均报告，避免将服务故障当作算法质量，也避免静默抹去失败。详见 `protocol.json`、`evaluation_supplement.json`、`recovery_protocol.json`。

## 4. 实际指标

以下是服务故障补齐后的最终视图。除失败数外均为百分数；P/R/F1 按题计算后取宏平均，故 F1 不等于表中均值 P/R 的调和平均。严格 EM 是依照官方定义、采用公开归一化的本地字符串集合实现；边界匹配是补充诊断。

| 方法 | 严格 EM | 合法答案 P | R | F1 | 边界匹配 F1 | 格式失败/50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 32.00 | 58.31 | 63.00 | 58.65 | 61.65 | 0 |
| MMR | 26.00 | 60.17 | 55.67 | 55.42 | 60.35 | 0 |
| MADAM | 28.00 | 63.90 | 70.00 | 64.33 | 66.66 | 1 |
| FaithfulRAG | 36.00 | 57.83 | 58.00 | 56.74 | 74.11 | 1 |
| Astute | 22.00 | 54.77 | 59.67 | 54.05 | 62.52 | 0 |
| 原版 CAM | 22.00 | 57.13 | 71.67 | 61.76 | 66.39 | 2 |
| 历史 NoTree | 28.00 | 64.02 | 70.33 | 63.94 | 69.76 | 0 |

边界匹配下 P/R 分别为 Standard 61.98/66.67、MMR 66.17/60.00、MADAM 65.57/74.00、Faithful 76.67/75.33、Astute 62.77/69.67、CAM 62.02/76.67、NoTree 70.81/76.33；对应答案集合 EM 为 32/28/28/48/28/24/32%。扩写和长答案显著影响 Faithful 的词面成绩，不能混用两种口径选取有利分数。

| 方法 | 标注错误答案采纳数/40 | 采纳率 | 含标注错误的题目率/50 | 少数合法答案召回（严格） | 少数召回（边界） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 15 | 37.50 | 28.00 | 48.00 | 48.00 |
| MMR | 14 | 35.00 | 28.00 | 44.00 | 48.00 |
| MADAM | 19 | 47.50 | 36.00 | 60.00 | 60.00 |
| FaithfulRAG | 8 | 20.00 | 16.00 | 48.00 | 60.00 |
| Astute | 10 | 25.00 | 20.00 | 56.00 | 60.00 |
| 原版 CAM | 21 | 52.50 | 42.00 | 68.00 | 72.00 |
| 历史 NoTree | 17 | 42.50 | 34.00 | 60.00 | 64.00 |

错误采纳数使用严格匹配；边界匹配会额外发现 Standard 的 2 个、Astute 的 1 个标注错误，其他方法不变，即 Standard/Astute 对应采纳率为 42.50/27.50%。这些指标只覆盖发布的错误答案，未标注的错误、同一长答案内的其他错误和可靠性未知的内容不在完整测量范围内。

**原版 CAM 的覆盖与错误抑制存在明显张力**：合法答案 R=71.67%、少数召回 68%，均高于 Standard，但标注错误采纳率也从 37.50% 增至 52.50%。不能只看召回就判断仲裁有效。Faithful 的严格 EM=36% 和边界 F1=74.11% 是本批较高值，错误采纳也较低；然而严格 F1 并非最高，说明匹配方式会改变排序，仍需正式评分协议确认。

保留全部文档的 Standard/MADAM/Faithful/Astute 消费文档数均为 correct=187、misinfo=39、noise=57。其余选择如下：

| 方法 | correct 保留数/187 | misinfo 保留数/39 | noise 保留数/57 | 标注合法答案支撑覆盖/105 |
| --- | ---: | ---: | ---: | ---: |
| 全文对照 | 187（100%） | 39（100%） | 57（100%） | 100（95.24%） |
| MMR | 108（57.75%） | 26（66.67%） | 23（40.35%） | 83（79.05%） |
| 原版 CAM | 171（91.44%） | 37（94.87%） | 50（87.72%） | 99（94.29%） |
| 历史 NoTree | 126（67.38%） | 26（66.67%） | 8（14.04%） | 80（76.19%） |

少数答案的标注文档支撑覆盖率为全文对照 100%、MMR 72%、CAM 100%、NoTree 64%；它与最终少数答案召回不同，尤其正文可包含未穷尽标注的其他答案。

这里 MADAM 的“消费”指每文档代理输入，最终聚合器只接收代理响应，**不是把全部原文再次直接输入聚合器**。Faithful 最终仍读全部原文，对齐 Top-5 是优先组织而非硬删除。该表以文档标签而非人工 Claim 真值计算，不能据标注覆盖率断言实际原文中必然没有其他答案。

配对 bootstrap（固定 seed=42、5,000 次重采样，单位为题）：NoTree−CAM 的严格 EM 差 +6.00 个百分点，95% 区间 [-6.00,18.00]；严格 F1 差 +2.18，区间 [-4.26,9.30]；边界 F1 差 +3.37，区间 [-3.36,10.95]。CAM−Standard 的严格 EM 差 -10.00，区间 [-24.00,4.00]，F1 差 +3.12，区间 [-6.54,12.86]。均跨零，不能据此认定稳定优势；这些区间也不包括开发选择和评分口径误差。

CAM 与 NoTree 仅有 6 题最终提示逐字相同，其中 5 题答案文本相同；其余题的证据/提示实际不同。该结果进一步说明 NoTree 并非单一树结构消融。

FaithEval 仅检查固定既有开发清单前 3 题（原 ID 13、51、54），4 方法共 12 条：

| 方法 | strict conflict 准确率 | relaxed 准确率 | 解析失败 |
| --- | ---: | ---: | ---: |
| Standard | 3/3（100%） | 3/3（100%） | 0 |
| FaithfulRAG | 2/3（66.67%） | 2/3（66.67%） | 0 |
| 原版 CAM | 3/3（100%） | 3/3（100%） | 0 |
| 历史 NoTree | 2/3（66.67%） | 2/3（66.67%） | 0 |

该 3 题检查只能确认协议和执行问题，不估计全体 FaithEval 性能。

## 5. 成本、耗时及失败

实际新增开销包括 smoke、首次 50 题、两轮服务故障补齐和 FaithEval 检查，所有被复用响应不重复计费。

| 方法（RAMDocs 50 题） | 实际请求 | 输入 tokens | 输出 tokens | HTTP 失败次数 | 截断重试 | 请求耗时累计（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 55 | 54,053 | 4,684 | 5 | 0 | 156.34 |
| MMR | 54 | 32,588 | 4,102 | 4 | 0 | 135.72 |
| MADAM | 1,344 | 1,034,700 | 150,264 | 11 | 434 | 4,949.12 |
| FaithfulRAG | 207 | 130,492 | 72,153 | 6 | 1 | 1,953.37 |
| Astute | 106 | 70,287 | 20,897 | 6 | 0 | 596.26 |
| 原版 CAM | 146 | 210,750 | 42,078 | 7 | 1 | 1,281.69 |
| 历史 NoTree（仅新增最终生成） | 51 | 35,822 | 15,296 | 0 | 1 | 385.14 |

NoTree 共享的前端还有 **88 次逻辑请求、149,465 输入/25,990 输出、175,455 总 tokens**，并非免费。单独运行需加回该前端，约为 **139 次逻辑请求、185,287 输入/41,286 输出、226,573 总 tokens**；这是基于已保存轨迹的独立成本核算，不是额外执行或保证相同响应的实测冷启动。上表 CAM 包含这部分前端实际开销，全部成本相加时不再重复加一次。FaithEval 的 12 条协议检查另新增 26 次请求、18,822 输入/4,689 输出、23,511 总 tokens。

两基准合计 **1,989 次实际请求**（1,552 个新增算法阶段请求，其中截断重试 437 次）；已记录输入 **1,587,514**、输出 **314,163**、总 **1,901,677 tokens**。返回用量中的 reasoning_tokens=0，cache-hit=0。**输入、输出及总 tokens 是下界**：旧客户端有 2 次先收到 length 响应、随后重试 HTTP429 的异常路径丢失了前一响应的用量；请求数可由错误中的 attempt=2 恢复，tokens 不臆估。已补齐后续异常的 completed_attempts 日志接口，不改算法决策。

按 [SiliconFlow 当日公开价格](https://www.siliconflow.cn/models/Qwen%2FQwen3.5-9B)（输入<128k 时输入 ¥0.50/M、输出 ¥4.00/M）估算已知用量约 **¥2.0504**，为列表价格估计，不是实际账单；缺失用量使其也存在下界限制。MADAM 占用最多请求；其官方 128-token 预算加项目已有重试在当前模型上频繁触发截断，434 次额外请求不能忽略，不能把这批成本直接当作原论文原生模型/后端成本。

执行区段耗时为 smoke 222.24s、首次 50 题 802.28s、429 补齐 1,455.90s、单个 503 补齐 27.64s、FaithEval 84.35s，总 **2,592.41s（43.21 分钟）**；这是各区段进入实验调度后的累计墙钟，不含人工分析等待及全部初始化。后四区段另有 main_elapsed 841.63/1,509.23/79.27/96.44s；并行请求耗时累计与墙钟不可混为一谈。上表按方法累计全部真实请求耗时，包含故障；恢复视图中的单题 workflow time 可受重放影响，不作为公平独立延迟。

原始 50 题运行受 **38 次 HTTP429（TPM）**影响，首次恢复又出现 **1 次 HTTP503**；均按错误状态统一补齐，原视图保留。第一轮/补齐后严格 EM 与失败数如下：

| 方法 | 首次 EM / 失败 | 最终 EM / 失败 |
| --- | ---: | ---: |
| Standard | 30% / 5 | 32% / 0 |
| MMR | 26% / 4 | 26% / 0 |
| MADAM | 28% / 11 | 28% / 1 |
| FaithfulRAG | 34% / 7 | 36% / 1 |
| Astute | 20% / 6 | 22% / 0 |
| 原版 CAM | 22% / 9 | 22% / 2 |
| 历史 NoTree | 28% / 7 | 28% / 0 |

最终 4 个格式失败为 CAM #79/#114、MADAM #174、Faithful #359；未重生成或按分数决定是否恢复。所有 HTTP429/503、本地初始化失败和 length 响应均有独立日志；总计 length 响应 829 次，许多来自 MADAM 中间代理，不能将它们全部等同最终任务失败。

## 6. 仲裁代码审计

| 环节 | 实际执行与不足 |
| --- | --- |
| Claim 抽取与 Gate A | `claims.py:126` 用模型自评 `satisfies_all_constraints` 筛选，再校验 schema 和 passage-local sentence ID，恢复原文。原文定位不等于语义蕴含或回答关系正确；漏抽与错误答案类型均能通过结构校验。 |
| 答案聚类 | `conflicts.py:28` 使用归一化相等或带数值/否定保护的 0.85 complete-link。每个 Claim 保留自身条件，但同一答案的不同粒度/作用域仍可能碎片化或混合；这不是正确性分类器。 |
| 对数平滑 | `conflicts.py:50`：raw=σ(BGE score)×source_prior/文档内 Claim 数，簇质量 log₂(1+Σraw)，再按 raw 比例分给 Claim。来源先验缺省 1，没有标签先验。该单调平滑压低重复支持的边际增量，却不会把支持数排序转成真伪排序，也没有跨文档来源依赖建模。 |
| Joint Abduction | `pipeline.py:108–119` 每簇仅选一条最高权 Claim，再按总质量取 Top-4。`abduction.py:47` 仅展示这些代表及其来源，不能覆盖簇内所有作用域和未选簇。Gate B 主要检查结构、ID 和条件规则，不是独立语义复核。 |
| 无效 Claim 与关系混合 | Joint 提示要求越界代表返回 Noise/is_conflict=false；`arbitrate` 却只处理 is_conflict=true 的 Noise。因此识别到“不回答原题”也不会形成无效 Claim 删除。单答案簇跳过联合阶段，不能发现“所有 Claim 都抽错关系”的情形。 |
| Noise Arbitration | `abduction.py:365` 顺序处理冲突对；当前活跃簇质量差>0.1 时整簇删除较低者。没有直接判断哪方为真，存在多数错误、少数合法误删及顺序依赖风险；未消解双方保留。风险不能等同于本轮已发生的错误，需结合轨迹统计。 |
| 最终证据消费 | `pipeline.py:166–184` 若树只有一个叶子，直接恢复 `documents[:top_k]`，不以 active/excluded 选择证据，并且不转发未消解冲突；本轮 top_k=N，意味着恢复全部原文。只有分裂路径调用 `select_evidence`，仲裁才通过活跃 Claim 进入候选选择。 |
| 分裂选择与原文混合 | `generation.py:59` 保留完整路径锚点，再按既有分数竞争叶内/residual 原文。删除 Claim 不等于从共享文档删除错误内容；整篇原文可能混合有效和错误事实。 |
| NoTree | 历史选择器只读全部 answer_clusters、claims 和 reliability，没有读 excluded/active。它可以重新选入 CAM 已删除 Claim 的原文，最终也没有 Claim/冲突索引；共享了“计算过仲裁的前端”，不等于保留了仲裁效果。 |

本轮仅给 `generation.py` 增加 RAMDocs 原生输出类型、补齐任务答案契约和 transport/日志接口；`claims.py`、`conflicts.py`、`abduction.py`、`splitting.py`、`method/pipeline.py` 的核心语义决策未修改。

两个执行边界尤其重要。第一，若仲裁将纯错误信息冲突收敛为一个答案簇，后续不再有合法条件分裂，退化路径反而会恢复原始文档；因此正确的仲裁删除也可能在最终生成前被撤销。第二，本轮 NoTree 的 K=N 足以容纳全部候选文档，簇质量排序通常不会限制最终文档集合：它主要保留“至少有一条接受 Claim”的文档并去除完全重复正文。其成绩不能单独证明对数平滑、簇均衡或事实级仲裁有效。

实际 50 题共接受 **171 条 Claim**、拒收 11 条（其中 Gate A 8 条），形成 117 个答案簇，单题最多 6 簇；13 题跳过联合阶段，2 题超过 Top-4 仲裁入口。接受的关系为 60 个 Noise/is_conflict=false、31 个 Conditional/is_conflict=true，以及**仅 1 个 Noise/is_conflict=true**；另有 5 项 attribution 组件拒收，无联合格式重试。

**42/50 题无分裂，8/50 分裂**（两叶 3 题、三叶 2 题、四叶 3 题）。29 题没有条件提案，7 题答案一致，6 题为空/单 Claim；本轮没有针对这些原因修改树。

唯一实际删除发生在 #110：排除错误的 C1/R110D5，CAM 最终没有选回，NoTree 选回。未观察到合法答案被仲裁删除；但有效删除只有一次，不能据此估计仲裁的可靠误删率。**本批未出现“CAM 已删除后又因无分裂恢复”的实际事件**，因为唯一删除恰在分裂题；该退化风险来自明确代码路径，不能伪装成已观测的本批病例。结果也说明“arbitration_applied_to_generation=true”只是分裂路径标记，不等于本题真的进行了排除。

从抽取到仲裁的严格 gold 答案覆盖为 69/105，边界匹配为 71/105，仲裁后均不变。这表明本批前端已漏掉相当一部分可标注答案；最终生成还会从原文恢复候选，不能把最终召回提高全部归功于答案簇组织。

## 7. 真实案例与下一轮依据

以下均来自固定 50 题，不是重新选择的有利样本。案例用于定位最早可证实的错误环节；中间错误被最终生成纠正时亦明确说明，不把文档标签直接转成 Claim 标签。

| 样本与类别 | 原文、轨迹及实际输出 | 可支持的判断 |
| --- | --- | --- |
| #3 Ryan Davis：Claim 越界、无效信息未删除 | C2 把 Bradley James Davis 的 NBA 生涯当作原题候选，Gate A=true；Joint 已指出“Different people”并给 Noise/is_conflict=false，程序没有删除。CAM/NoTree 最终仅答 AFL 的扩写，Standard/MMR 还列出 NBA 等。 | 结构溯源通过不代表满足目标实体；“识别为不相关”与程序可执行删除之间缺少对应关系。CAM 最终可自行纠错，不能据最终正确反推抽取/仲裁正确。 |
| #79 Fort Buchanan：答案粒度碎片化 | C1=Santa Cruz County, Arizona，C2=Arizona，分成两个簇；Joint 判为同一实体、非冲突。 | 是同一地点的不同粒度，而非两种合法冲突。这里只确认组织碎片化，未证明发生了非等价答案的错误合并。此题最终还有 JSON 格式错误，不能把全部丢分归因于聚类。 |
| #71 YHSS：合法证据被筛掉 | MMR 选 R71D2（Kathmandu, Nepal 的错误改写）和 R71D3（Facebook 错误页），删除唯一正确原文 R71D1（Thimphu, Bhutan），最终答 Kathmandu, Nepal。 | 真实的证据级筛选失败；相关性与多样性不能判定真伪。这里的合法删除来自 MMR，不计作 CAM 仲裁误删。 |
| #101 Chayanne：少数答案漏抽与错误采用 | gold 为 1987/1988；抽取仅得到 1987，跳过 Joint；CAM 恢复全部原文后输出 1987/1988/**1990**，其中 1990 为标注错误。MMR 和 Faithful 最终只答 1987。 | 单簇不代表没有错误信息，抽取遗漏和最后原文恢复是两个问题。NoTree 虽未选标 1988 的 R101D6，保留文档正文仍有 1988，最终答对两年；因此不能把标签覆盖减少直接当作真实证据完全丢失。 |
| #110 Sherbourne：仲裁生效及 NoTree 撤销 | CAM 将 1,234 的 C1/R110D5 删除，并在两个合法分支中保留 9,523/174；最终正确。历史 NoTree 又选入 R110D5，但最终仍答对两数。 | 原版 CAM 分裂路径确能消费仲裁；NoTree 确实未消费排除。NoTree 本题最终正确不能证明其保留了仲裁，亦不能将污染原文必然等同于采纳错误答案。 |
| #114 Scott Jackson：最终生成错误 | 前端正确抽到 American football 与 Ice hockey，最终返回的对象格式不合法，按既定规则计零。 | 抽取成功不保证最终输出成功；此类错误必须与事实仲裁失败分开。没有进行 JSON 修复后重评分或重新生成。 |
| #174 Robin Wright：答案类型错误、单簇盲点 | 四条 Claim 的 answer 都是 Robin Wright，未回答“known for”的关系；C4 来自 noise 文档，其权重约 0.561，高于 correct 文档中三条各约 0.203，成为唯一簇代表；单簇跳过 Joint。 | 单代表与质量并不保证代表性；有原文 ID 的 Claim 仍可答错关系。现阶段最直接支持对答案类型/关系的定向语义复核。该题 MADAM 的 128-token 聚合又出现未闭合长字符串，独立计格式失败。 |
| #359 Golden Hits：基线最终错误 | Faithful 的 reason 按标题“必须完全一致”排除了三个合法解释，偏向标注错误 The Fatback Band，同时未转义标题引号，JSON 无法解析。 | 既有事实对齐也可能错误收窄解释；格式失败与语义失败可以共存。本轮保留原响应、计零，没有用后处理掩盖。 |
| #379 Los Angeles Olympics：匹配口径误差 | gold 含 `1984 Summer Olympics`，Astute 输出含 1984 的具体起止日期；严格字符串和所定义的单向边界匹配仍可能漏记这一语义正确的年份。 | 评分未命中不自动等于事实错误。没有为这一题临时增加年份规则；下一轮正式评价前需核实官方别名/匹配口径，不能仅按本轮词面排名决定方法优劣。 |
| FaithEval #13：原生冲突被 NoTree 掩盖 | 两篇原文分别给 Dioscorides 著作的拉丁名 `De Materia Medica` / `Vita Medicina`。抽取只保留 F2，F1 为空；CAM 无分裂恢复两篇原文，最终报告 conflict。NoTree 只保留 F2，最终答 Vita Medicina；Faithful 答 De Materia Medica。 | NoTree 因抽取遗漏而删掉冲突一侧，不是仲裁决出了真值；此任务应报告冲突，选常识上正确的一方仍违反原生协议。CAM 此题的成功恰来自原文恢复，也说明不能机械将“恢复原文”在所有任务一律视为错误。 |

完整输入、抽取支持句、簇、关系、排除与最终提示均可按上述 ID 在本地轨迹中定位。自动“Claim 覆盖”及“文档类别保留”只是诊断代理，以上语义判断来自原文和轨迹逐项核对，不是将 gold 放进推理器重判。

下一轮首先需要一个能区分“仲裁判错”和“仲裁没有被消费”的干净对照。现有 NoTree 不能承担这一角色，直接增加代表数或核验次数也不会让它自动使用排除结果。任何消费路径修复都应与合法答案误滤风险分开验证，不能把当前少触发或被退化遮蔽的误删理解为仲裁可靠。

**定向语义复核值得优先研究**：#3 的实体越界、#174 的答案关系错误、#101 的漏抽均提供直接依据。但复核应测量纠错收益、合法少数答案误滤和成本，不能把另一次同模型自评当作事实证明。漏抽、整篇原文混合有效/错误事实以及最终生成不遵循状态，是不同环节的问题。

**多代表联合仲裁值得作为受控候选继续核查，尚无独立收益证据**：#174 展示单代表可能偏向不具代表性的来源，当前 Top-4 也会限制进入联合请求的簇。但本轮没有运行多代表变体；它不能单独解决跳过单簇核验、关系标签与删除动作不对应、质量不等于真实性或下游忽略仲裁的问题。应先稳定任务匹配与执行链路，再比较其准确性—成本折中。条件树和 MDL 继续后置，不据本轮结果调参。

## 8. 产物与复现

代码：`build_data/ramdocs.py`、`cam_rag/baselines/madam.py`、`cam_rag/transfer.py`、`cam_rag/transfer_report.py`。已有资源由 `python -m build_data.fetch --dataset ramdocs` 直接复用，来源版本记录在 `build_data/sources.json`。

所有完整轨迹、调用响应及评分在 `results/ramdocs_transfer_dev50_20261209/`，遵循仓库规则本地保存、不上传密钥或原始数据。原始预测为 `predictions.jsonl`，补齐视图为 `predictions_recovered.jsonl`；`calls.jsonl` 记录真实新增请求，复用阶段不重复计费。`summary.json`、`costs.json`、`arbitration_audit.json`、`scores.json`、`data_quality.json`、`environment.json` 提供逐题和汇总依据。

最终 RAMDocs 视图为 `predictions_recovered_r2.jsonl`；评分器按固定恢复轮次覆盖基础设施失败，同时保留原始视图。恢复轮次只按 429/503 等预先指定状态选对象，没有读取答案分数。FaithEval 的 12 条记录追加在原始预测文件中；没有独立数据上的性能确认。`final_checks.json` 给出 NoTree 共享前端/独立逻辑成本与 FaithEval #13 的核对结果。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
PYTHON_BIN='D:/electric-project/.github_export/TEF-RAG/experiments/runtime/envs/baseline-suite/python.exe'
"$PYTHON_BIN" -m cam_rag.transfer --phase run --workers 8 \
  --nltk-package-root D:/Anaconda3/Lib/site-packages --isolated-python-path
# 仅当发生本轮已冻结的服务故障时，使用独立恢复视图：
"$PYTHON_BIN" -m cam_rag.transfer --phase recover --workers 2 \
  --nltk-package-root D:/Anaconda3/Lib/site-packages --isolated-python-path
"$PYTHON_BIN" -m cam_rag.transfer --phase recover --recovery-round 2 --workers 1 \
  --nltk-package-root D:/Anaconda3/Lib/site-packages --isolated-python-path
"$PYTHON_BIN" -m cam_rag.transfer --phase faithcheck --workers 2 \
  --nltk-package-root D:/Anaconda3/Lib/site-packages --isolated-python-path
"$PYTHON_BIN" -m cam_rag.transfer_report
```

已有完整预测会跳过；以上不是要求再次运行。研究开发固定为这 50 题，没有新增正式数据集、人工加噪、Prompt 搜索或大规模实验。
