# CAM-RAG V2

面向多条件、高噪声知识库的推理时条件化知识组织层。当前代码在现有 Python 模块内完成 V2 核心改造：声明抽取 → 答案等价聚类与对数平滑 → 簇代表对比溯因 → 两段式香农熵 MDL 建树 → 单次生成。

**当前决策（2026-12-04）：ConditionalQA 退出后续实验，默认主线为 CondAmbigQA 与 FaithEval-Inconsistent。** 已有数据、适配、题号清单及结果保留供历史复现。非退化生成恢复为只取路由选中叶内的 Top-K 原文，不再补充原始 Dense Top-K；0.05 软路由与首对象解析保留。

**历史实验（2026-12-02）：Qwen3-8B 同 50 题 V2/CF 生成及 Llama 交叉 G-eval 已完成，46 项离线检查通过。** 本次仅增加显式 `--disable-thinking` 请求开关，V2 与 CF 统一关闭 thinking；算法、提示词模板、检索、输出预算、temperature=0 和截断重试规则均保持不变。双方各 50 条且无遗漏/重复，全部使用新模型生成，不重放 Llama 响应。结果在 `results/cam_rag_v2_dev50_qwen3_8b_20261202/`。

| Qwen3-8B 同 50 题开发指标 | V2 | CF |
| --- | ---: | ---: |
| 答案代理 F1 | 23.49% | 23.35% |
| 条件代理 F1 | 9.81% | 8.77% |
| 联合代理 F1 | 3.59% | 3.20% |
| 引文精度代理 | 36.89% | 35.29% |
| 输出失败 | 0/50 | 0/50 |
| 生成 HTTP 调用 | 197 | 50 |
| length 重试 | 0 | 0 |
| token 总量 | 400498 | 67977 |

V2 共 100 次抽取、47 次联合溯因、50 次最终生成；3 题未产生多个答案簇，跳过联合溯因。所有生成请求均正常返回，无 HTTP 错误或截断重试。47 次联合 JSON 全部可解析；仍有 240 条非法 Claim 和 64 条溯因组件拒收记录，按既有逐条拒收规则保留其他合法结果，未中断整题。

与此前 Llama-3.1-8B 对照相比，联合 JSON 整体拒收从 27/48 次降至 0/47 次，分裂题从 6/50 增至 11/50。两轮的 100 个抽取 Prompt 和 50 个 CF Prompt 逐字相同，但模型、分词器、聊天模板和 Qwen thinking 开关不同，不能把差别全归为单一原因。此前 Llama 完整结果在 `results/cam_rag_v2_dev50_joint_20261202_v2/`；其中记录调用 199/50 不包含旧 HTTP 400 未返回用量的额外 1–2 次尝试。

Qwen V2 相对同模型 CF 的答案代理 F1 仅高 0.14 个百分点，条件高 1.05 个百分点。39 题未分裂，其最终证据和 Prompt 与 CF 相同，但只有 13 题文本逐字相同，整体分差仍包含同 Prompt 的服务输出差异。以上为开发集词面代理诊断；按用户后续请求进行的独立语义裁判见下，未调参或扩展生成实验。

**Llama-3.1-8B 交叉 G-eval（同 50 题，分数范围 0–1）：** 使用项目已有 CondAmbigQA rubrics 的 `whole-output` 聚合，对完整分支集合分别评答案与条件正确性，DeepEval 4.3.6 以 top-20 logprobs 加权。此为自定义 Llama 裁判和整体聚合，不等同官方 GPT-4o-mini/分支配对指标。

| G-eval | V2 | CF |
| --- | ---: | ---: |
| 答案正确性 | 0.2902 | 0.2862 |
| 条件正确性 | 0.2692 | 0.2588 |
| 正式裁判调用 | 100 | 100 |

100 份保存答案均保持原文；200 次正式裁判调用全部正常返回，共 191177 tokens，另有 1 次成功能力验证（499 tokens），旧模型名 404 和一次模型列表查询单独记录，不参与评分。逐题评语、原始响应及数值 token 概率保存在 `results/cam_rag_v2_dev50_qwen3_8b_20261202/llama_geval_20261202/`，完整总表为该目录的 `comparison.json`。

V2 答案/条件均值仅高 0.0040/0.0104；11 题分裂组条件分为 0.3139/0.2415。相同裁判 Prompt 的重复评分亦有波动：答案 13 对的平均绝对差为 0.0147，条件 31 对为 0.0137，因此不能据本轮小幅总分差认定稳定优势。单 worker 裁判改为顺序执行，且本次关闭 SDK/DeepEval 连接重试，确保失败即停；无答案重生成或额外调参。

研究定义见 [V2 方法文档](docs/CAM_RAG_问题定义与方法定义_V2_含新旧代码修改对照.docx)。v1 实验、过期配置及旧 README 已移入本地 `backup/cam_rag_v1_20261201/`，不再用于 V2 续跑或结果主表。`results/` 保存本地 V2 开发输出。源码、配置、测试夹具、统计和研究文档上传 Git；原始数据、模型缓存、虚拟环境、实验结果、备份和本地开发历史不上传。

## 安装与数据

Python 3.10+，运行脚本使用 Bash（Windows 可用 Git Bash）。

建议先创建并激活仓库内的 `.venv`，再安装依赖；当前机器已有的科学计算包可用 `python -m venv --system-site-packages .venv` 复用。Windows Git Bash 激活命令为 `source .venv/Scripts/activate`，Linux/macOS 为 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
bash scripts/prepare_data.sh
# 如果网络需要代理，显式传入当前环境的代理地址：
# bash scripts/prepare_data.sh --proxy http://HOST:PORT
```

采集脚本从官方仓库下载固定版本，已有文件直接复用；重新下载使用 `--overwrite`。下载失败直接报错，不自动改用镜像。来源及版本见 [build_data/sources.json](build_data/sources.json)。原文件位于 `data/raw/`，统一文件位于 `data/normalized/`，均不纳入 Git；可复现的计数保存在 [data/stats.json](data/stats.json)。

| 基准 | 原生划分及条数 | 证据与评测状态 |
| --- | --- | --- |
| [CondAmbigQA-2K](https://huggingface.co/datasets/Apocalypse-AGI-DAO/CondAmbigQA-2K) | train 2,000 | 每题原始 20 个 Wikipedia 片段，保留条件、答案和引文 |
| [ConditionalQA](https://github.com/haitian-sun/ConditionalQA) | train 2,338 / dev 285 / test 804 | 全部 652 篇政策网页；每题使用其对应的完整源网页，test 答案未公开 |
| [SituatedQA](https://github.com/mikejqzhang/SituatedQA) geo | train 3,548 / dev 1,398 / test 506 | 提供问题、地点与答案，未附检索证据 |
| SituatedQA temp | train 6,009 / dev 3,423 / test 2,795 | 提供问题、时间与答案，未附检索证据 |
| [FaithEval](https://github.com/SalesforceAIResearch/FaithEval) | inconsistent test 1,500 / counterfactual test 1,000 / unanswerable test 2,492 | 保留原始任务语义和反事实选择题；无答案子集中有 1 条真实空上下文 |

合计 **28,098** 条，保持原生划分，没有另行随机切分。CondAmbigQA 在发布包中叫 `train`；此处仅按其原名使用，不能据此声称有独立测试集。ConditionalQA 的原始 `test_no_answer.json` 指答案被隐藏，不能把它解释为全部不可回答。

SituatedQA 的[官方说明](https://github.com/mikejqzhang/SituatedQA#situatedqa-retrieval-based-baselines-dpr)使用 2021-02-20 Wikipedia dump，预处理语料需另行获取。当前完整整理公开 QA 标注，RAG 运行会在缺少证据时报错；需要先准备与实验协议一致的检索结果。不会用参考答案拼接证据。

## 统一 JSONL 格式

每行一个样本：

| 字段 | 含义 |
| --- | --- |
| `id` / `dataset` / `subset` / `split` | 全局唯一行标识与原生来源；原 ID 保存在 `metadata.source_id` |
| `question` / `query` | 原问题 / 实际检索与生成输入；ConditionalQA 包含 scenario，SituatedQA 使用原始 edited_question，FaithEval 反事实题包含全部选项 |
| `task` / `query_context` | 任务类型及时间、地点、场景或选项 |
| `evidence` | `{id, title, text, ...}` 的源证据列表，稳定 ID 与模型提示中的片段序号分开保存 |
| `references` | `{answer, aliases, conditions, evidence_ids, ...}` 的参考分支列表；不可回答为 `[]`，隐藏答案为 `null` |
| `reference_status` | `labeled` 或 `withheld` |
| `evidence_status` | `provided`、原始 `empty_context` 或缺少检索语料的 `missing` |
| `metadata` | 原始 ID 和仅供检查、评测的字段，不进入提示词 |

ConditionalQA 按原网页 HTML 元素构成证据块，附带上级标题，保留 `native_html` 用于官方条件评分；不会依据 gold evidence 过滤候选。CondAmbigQA 引文使用原始编号映射。FaithEval inconsistent 仅按显式 `Document:` 边界拆分，保留两篇冲突文档；justification 不进入证据。无答案、冲突和反事实的评测目标分别是拒答、报告冲突、遵循给定上下文。

## V2 方法与实现约定

| 模块 | 当前行为 |
| --- | --- |
| `retrieval.py` | 复用 BGE 稠密 Top-M 候选池，默认 M=20；答案、支撑片段和条件使用不带检索 query 前缀的归一化向量 |
| `method/claims.py` | 批量抽取 `{id, source_id, answer, statement, quote}`，保留原段落；`source_id/answer/quote` 对应文档中的 `passage_id/answer_text/support_span`；引文与源文本先归一化空白再匹配子串；非法 Claim 逐条拒收并写入 `rejected_claims`，同批合法声明保留，同段多条件可形成多个 Claim |
| `method/conflicts.py` | 按答案归一化或余弦相似度聚类；使用 complete-link，避免相似链串联合并；对每个答案簇的总权重做 log 平滑 |
| `method/abduction.py` | 按簇总权重选 Top-4 代表（同分稳定），一题最多一次联合请求；一次输出每簇条件/引文/日期和簇间三向关系，本地逐项校验后转为原有 MDL 提案；不发送溯因 Schema |
| `method/splitting.py` | 基于答案簇分布计算 Shannon 数据比特数；按锚点和支撑片段到条件的相似度软分配，严格正 MDL 增益才分裂 |
| `method/generation.py` | 显式上下文路由分差小于 0.05 时保留全部叶节点；非退化生成只提供路由叶内的 Top-K 原文及路径支持片段，最终输出按任务契约生成 |
| `method/pipeline.py` | 串接上述阶段，保存簇、仲裁、每个候选分裂的比特项、原始阶段响应和成本；本地模型编码共用锁 |

以下细节是明确的初版工程约定，不是已验证最优参数：

- 归一化保留冠词、数字、小数点、数值正负号和百分号，避免将选项 A 或 3.5 误清洗。余弦聚类前要求数量与否定标记一致：识别数字及英文 zero–twenty，防止将“four minutes / three minutes”或肯定/否定合并。这不等于完整的语义等价判定。
- 原始权重 `raw(u) = sigmoid(retrieval_score) × source_prior / 同源声明数`，未提供来源先验时显式取 1。簇总质量为 `W_y = log2(1 + sum(raw(u)))`，按原始权重比例分配回 Claim。该量是相对证据质量，不是真值概率；同源拆分不会重复增加其原始质量。
- Noise 在簇总质量差严格大于 `noise_weight_margin` 时移除低质量簇，否则保留双方并记录 `unresolved_noise`。Temporal 日期需有原文依据，只对代表及引用相同日期的成员执行时间仲裁，不将代表日期默认为整簇共有。Conditional 才可提出分裂，文档编号和来源名称不能充当条件。
- 两侧锚点固定归属，其余 Claim 的最高余弦分差不超过 `soft_assignment_margin` 时共享；共享权重每侧一半，递归继续传递局部权重。原段落可以被多个叶共享，最终统一去重和编号，并附支撑片段与条件映射。

```text
L_data(m) = W(m) H(p_m)                         # log2, bits
L_model(c1,c2) = log2(1 + tokens(c1) + tokens(c2)) + 1
DeltaL = L_data(parent) - L_data(left) - L_data(right) - lambda * L_model
```

`tokens` 采用固定的 Unicode 单词/标点切分，作为文档公式中的可复现计数约定。总权重守恒时，数据压缩项等于加权互信息、非负（允许浮点误差）；选择净增益最大的候选，且仅在 `DeltaL > 0` 时分裂。树保存 `parent_data_bits/left_data_bits/right_data_bits/data_gain_bits/model_bits/penalty_bits/gain`，不再使用平均矛盾率冒充熵。

**未分裂退化的边界：** 判断完整树的叶节点，而不是路由后叶数；未分裂时恢复仲裁前的 Dense Top-K。ConditionalQA 最终 Prompt 与相同证据下的 Flat 逐字一致，不附加 reasoning、树、场景补充或冲突信号；trace 如实标记 `generation_contract=flat`。FaithEval 保留原生 `answer` 与 `unknown/conflict` 规则，其他任务保留 CF 契约；这些路径及 ConditionalQA 分裂路径继续传递非空 `unresolved_noise`。最终生成预算仍由原配置控制。

**分裂路径的证据保留：** 显式上下文与叶路径的最高、次高余弦分差 `< 0.05` 时，按得分稳定降序返回全部叶，标记 `soft_all_branches`；其余情况保持最高分单叶，无显式上下文仍保留全部叶。每个路由选中叶只取叶内按原检索顺序排列的前 `top_k` 篇文档，最终去重并保留原检索顺序；不补充路由叶外的 Dense Top-K 文档。软路由选中多叶时合并这些叶各自的 Top-K。最终提示按路由路径及支持片段组织答案，不再鼓励使用路径外证据。

当前 Prompt 版本为 `soft-routing-leaf-only-flat-degeneration-v6`。运行时各阶段仍统一取首个完整 JSON 对象，校验字段、笔记完整性并拒绝 `finish_reason=length`，解析器版本保持 `first-complete-json-object-v2`。ConditionalQA 的原生契约与上述 Flat 退化仅作为历史兼容保留；既有 v5 实跑见 `results/conditionalqa_train50_cam_cf_v5_qwen3_8b_20261203/overview.md`，不因本次回退改写成绩。本次未调用模型。

开发观察与后续事项：先前引文整题失败问题已通过逐 Claim、逐提案拒收修复。当前真实对照保留 677 条 Claim、拒收 153 条，接收 52 条关系（14 条为 Conditional 冲突），其中只有 6 题经 MDL 分裂；通过字面检查不代表语义已验证，联合 JSON 格式问题仍需解决。Exp 2 尚未运行；无分裂退化恢复已过滤噪声的风险仍待核对 `excluded` 与最终 `evidence_ids`。

## 配置与后续运行入口

[configs/cam_rag.json](configs/cam_rag.json) 是未冻结的 V2 起点：`cluster_sim_threshold=0.85`、`abduction_top_clusters=4`、`mdl_lambda=0.1`、`max_depth=2`。当前每批 10 段、每段最多 3 条声明和 4096/768/2048 tokens 的抽取/溯因/最终生成预算；声明上限可能截断条款覆盖，后续需验证。文档建议的 λ={0.05,0.1,0.2,0.4} 扫描尚未执行。v1 的 `max_abduction_pairs/max_cluster_pairs`、`generation_mode=per_leaf` 配置已移出活动目录，不做隐式兼容。

以下命令用于显式启动默认主线；固定开发集运行需另外指定 `--ids-file`：

```bash
export CAM_RAG_BASE_URL="https://YOUR-SERVICE/v1"
export CAM_RAG_MODEL="YOUR-MODEL"
# 通过安全方式设置 MODEL_API_KEY 环境变量。
bash scripts/run_cam_rag.sh --api-key-env MODEL_API_KEY \
  --output-dir results/cam-v2 --device cpu

# 同一最终生成预算的现有三基线；默认 2048 tokens，与 V2 默认配置一致。
bash scripts/run_baselines.sh --api-key-env MODEL_API_KEY \
  --max-tokens 2048 --output-dir results/baselines-v2 --device cpu

# 五项基线（CoN prompting、Astute RAG、FaithfulRAG 的方法与资源准备见下方链接）。
bash scripts/run_baselines.sh \
  --methods flat mmr chain_of_note astute_rag faithful_rag \
  --baseline-config configs/baselines.json --api-key-env MODEL_API_KEY \
  --max-tokens 2048 --output-dir results/five-baselines --device cpu
```

[基线方法、论文/官方代码依据与复现边界](docs/baselines.md)说明三项新增方法的阶段、显式参数和成本统计。FaithfulRAG 另需准备 NLTK `punkt_tab`，并加载固定版本 MiniLM 对齐模型；多阶段 `--prepare-only` 只生成初始请求。

同一 50 题的七方法运行完成后，可将既有 CAM/CF 与五项新基线离线合并。下面的入口核对题号和关键运行参数，保存合并预测、proxy 指标、完整阶段成本及来源配置，不调用生成模型或 G-eval：

```bash
python -m cam_rag.baseline_report \
  --runs results/cam_rag_v2_dev50_qwen3_8b_20261202/generation \
         results/full_baselines_dev50_qwen3_8b_20261202/generation \
  --ids-file configs/validation_condambigqa_50.json \
  --output-dir results/full_baselines_dev50_qwen3_8b_20261202/comparison
```

`build_data.sample_dev` 可从单个有标注的规范化文件均匀无放回抽样（显式 `--count`、`--seed`、`--input`、`--output`），按原始顺序保存题号，已有清单不覆盖。`configs/validation_conditionalqa_50.json` 与 `configs/validation_faitheval_inconsistent_50.json` 均使用 seed=42；ConditionalQA 从 dev 的 285 题中抽到 49 题有答案、1 题不可回答，FaithEval-Inconsistent 从 test 的 1500 题中抽取 50 题作开发集。

这两个新开发集的七方法实验使用显式 `configs/baselines_mining_2048.json`，将全部样本的 Faithful 挖掘预算统一设为 2048，最终回答预算仍为 2048。`cam_rag.baseline_report` 按数据集分别输出 CondAmbigQA proxy、ConditionalQA EM/F1 及带条件指标、FaithEval-Inconsistent 关键词指标；汇总不调用额外 LLM 裁判。

任务原生契约修复后的 ConditionalQA 开发清单改为 `configs/validation_conditionalqa_train_50.json`：从 train 的 2338 题中 seed=42 均匀抽 50 题，实际均有答案；原 dev 清单保留供复现，不与新 train 清单计算前后分差。FaithEval 沿用原 50 题。CAM 使用 `single-call-native-task-unresolved-noise-v3`，两组各重新生成 50 题；新 ConditionalQA 清单同时重跑六项基线，FaithEval 复用既有基线。结果位于 `results/cam_native_contract_dev50_qwen3_8b_20261203/`，G-eval 继续暂缓。

默认输入为 CondAmbigQA 与 FaithEval-Inconsistent。ConditionalQA 已于 2026-12-04 退出后续主线，其读取、评分和历史结果保留；Counterfactual、Unanswerable、SituatedQA 仍可通过 `--input` 显式指定，不作为 V2 默认主线。`--prepare-only` 仅适用于基线，仍会运行本地检索；不是本轮执行的检查。GPU、代理、服务地址和密钥均通过显式参数或环境变量指定，不硬编码个人运行时。

可用 `--ids-file configs/validation_condambigqa_50.json` 指定既有开发题；这不是独立测试集。`configs/stress.json` 和 `configs/stress_ids_100.json` 保留可复用的噪声构造、隐藏进程编排和报告入口，已改为 V2 配置，但题号是 v1 已查看的开发样本，不宣称盲测。本轮没有构造噪声或运行压测。

## 输出、评测与验证范围

`ChatClient` 对 CAM-RAG、全部已实现基线和其他使用该客户端的请求执行同一截断规则：首次不额外设置 frequency penalty；仅当 `finish_reason=length` 时，保持原 Prompt、Schema 和预算，加入 `frequency_penalty=0.2` 重试一次。第二次仍截断则保留该结束原因，由对应阶段按原规则处理。`attempts/generation_attempts` 保留每次原始响应、结束原因、参数和用量，`usage` 合计两次 token；`llm_calls` 统计实际生成 HTTP 尝试，`stage_requests` 区分算法阶段数，不能漏算重试。网络失败不是截断重试的触发条件，本轮连接重试仍为 0。旧重放目录的客户端重试策略不匹配时拒绝复用。

Qwen3 等支持 thinking 的 vLLM 服务可显式传入 `--disable-thinking`，向所有方法及截断重试统一发送 `chat_template_kwargs.enable_thinking=false`，避免思考内容占用现有 JSON 输出预算。默认不发送该参数；运行元数据记录开关，续跑和重放须保持一致。

运行时保存 `run.json`、`predictions.jsonl`、`summary.json` 和 `scores.csv`。CAM 额外保存 `cam_trace`，记录 `method_version=v2`、答案簇、三向归因、`rejected_claims/rejected_attributions`、仲裁、完整树、路由及实际/逻辑调用数和 token。前端抽取、溯因成本必须计入总成本。`--cam-replay` 只复用 V2 中模型、端点以及阶段/Prompt/预算/发送 Schema/事后校验 Schema 全部一致且正常结束的请求，截断响应不复用；`--resume` 不能将旧协议结果混作 V2。

- ConditionalQA 保留官方 EM/F1、带条件评分及额外答案惩罚，条件引文映射回源 HTML 元素。
- CondAmbigQA 的 `proxy_*` 仅为词面诊断；`python -m cam_rag.condambigqa_geval` 是独立的显式 judge 入口，支持自定义交叉裁判与 `--compatible-judge --aggregation whole-output`；Qwen 裁判可加 `--disable-thinking`，本次已用 Llama 裁判。
- FaithEval 保留原生任务与严格/宽松关键词指标；关键词正确不等于语义验证。生成解析失败、截断均保留并计零，HTTP 错误直接报错。
- 基线失败恢复入口 `python -m cam_rag.recover` 保留，补跑结果必须标明预算/协议变化；不用于自动补跑 CAM 阶段。

```bash
python -m unittest discover -s tests -v
```

检查依赖本地已准备的真实基准文件。离线回归覆盖原文支撑、同段多答案、聚类保护、对数平滑、MDL 手算边界、共享质量守恒、仲裁、路由、真实历史响应解析，以及无网络的单次生成协议检查；编排测试使用脚本化阶段与固定向量，不验证嵌入或生成模型质量。离线检查不能代替模型验证。修复后的真实 50 题重放已完成，后端流程已执行，但该开发集代理比较不能替代语义裁判或独立测试。Windows 后台子进程继续统一复用 `cam_rag.runtime.hidden_process_options()`。
