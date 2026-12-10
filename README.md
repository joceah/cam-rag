# CAM-RAG

**V3.1 工程可靠性结果（2026-12-10）**：[中文报告](docs/core_results/cam_v31_reliability_20261210.md)。固定50题 A1结构失败0/50、完整仲裁49/50、1题局部拒收，fallback=0；严格F1=61.72%，仍有语义误排和排除后再生成。A2 F1=55.45%、开销更高，未证明拆分收益。旧响应16个最终格式失败可确定性恢复；[原始报告](docs/core_results/cam_v31_20261210.md)及结果保留。未扩展450题或重跑外部baseline。

**V3.1 工程协议更新（2026-12-10）**：默认 A1，联合核验全部候选簇、Claim 与原文；动态 Schema 使用固定 Claim key，句子引用由程序反查来源，无效组件局部拒收。补抽默认关闭，可在 CAM 配置中独立设置 `"recover_claims": true`；开启时须逐条核验并去重，不再默认 active；尚未进入初始 Claim 冲突仲裁的补抽保持 uncertain。A0 保留旧仲裁并转发逐 Claim 状态；`a0/a1` 均使用任务 JSON Schema 和统一的一次格式重试。通用入口 `python -m cam_rag.run --methods cam_rag --cam-config configs/cam_rag.json --cam-variant a1`，可选 `a0`、`a2`（独立核验后仲裁）或 `v2`（旧树流程）；A0/A1 不调用树与 MDL。旧冻结实验与原始结果保留在 `results/cam_v31_dev50_20261209/`。本轮协议、离线重放及实测结果见 `results/cam_v31_reliability_20261210/`，仅限既有固定样本，不扩大实验规模。以下为迁移及 V2 历史说明。

**当前阶段（2026-12-09）：异质证据冲突下的鲁棒 RAG。** 研究依据为 [V2.3 文档](docs/CAM_RAG问题定义与方法定义_V2.3.md)（正文版本 V3.0）。本轮以答案中心证据组织与事实级仲裁为研究方向，完成 RAMDocs 固定 50 题、7 方法迁移诊断和 FaithEval-Inconsistent 3 题协议检查；见 [迁移报告](docs/core_results/ramdocs_transfer_20261209.md)。原 CondAmbigQA / Condition-First 结果 [原位归档](docs/core_results/legacy_condambigqa_condition_first_archive.md)，不再继续运行或优化。条件树和 MDL 暂为后期可选模块，以下 V2 方法及实验说明保留供历史复现。

面向多条件、高噪声知识库的推理时条件化知识组织层。

**当前主方法（2026-12-08）：证据驱动的完整 CAM-RAG。** 原题约束下联合抽取局部条件、答案及支撑句 → 答案等价聚类与对数平滑 → 对比代表 Claim 的已有条件并归纳区分条件 → 冲突仲裁 → 残余感知的两段式 Shannon MDL 建树 → 锚点优先、residual 竞争的全局 Top-K 证据选择 → 单次最终生成。正式入口仍为 `python -m cam_rag.run --methods cam_rag --cam-config configs/cam_rag.json`。

阶段版本固定为 `sentence-id-local-condition-v2` / `joint-local-condition-contrast-v6` / `complete-path-anchor-residual-claim-index-v10`。默认 Top-M=20、Top-K=5、最大深度1、最多四叉；抽取/联合归纳/生成预算为4096/768/2048 tokens。本轮模型为 `Qwen/Qwen3-8B`，模型及端点仍通过 CLI 显式指定。

**Oracle、Oracle Evidence + CF 和 CAM without Tree 均为独立诊断，不替换主方法。** `scripts/oracle_condition_tree.py` 与 `scripts/cam_tree_ablations.py` 复用已保存轨迹；后者按答案簇权重选代表并轮询补证据，最终使用标准 CF。2026-12-08 消融新增124次最终生成、154040 tokens，零新增抽取/溯因调用；常规50题 NoTree 答案/条件/联合 proxy F1 为26.39/13.36/5.65%，当前CAM为25.13/11.84/4.57%。这些结果限于固定诊断集，未据此修改正式方法。对比汇总见 [消融报告](docs/core_results/cam_tree_ablations_20261208.txt)，盲构树诊断见 [Oracle报告](docs/core_results/oracle_condition_tree_20261208.txt)。完整轨迹保留在本地 `results/cam_tree_ablations_20261208/`，原始数据、模型和完整结果仍按 `.gitignore` 保留在本地。

以下带日期的记录是历史实验，版本以对应运行元数据为准。

**历史决策（2026-12-04）：ConditionalQA 退出后续实验，默认主线为 CondAmbigQA 与 FaithEval-Inconsistent。** 分裂生成按叶内 Claim 支撑权重排序，以每叶锚点保底和轮询共享全局 Top-K 预算，Prompt v7 使用证据池与分支索引；0.05 软路由、未分裂行为与首对象解析保留。已有数据、适配、题号清单及历史成绩保留供复现。

**本轮重跑（2026-12-04）：** Qwen3-8B 同一 CondAmbigQA 50 题 CAM 单独重跑完成，实际最终上下文全部为 5 篇；10 道分裂题的 32 个叶分支均有锚点。答案/条件/联合 F1 为 23.57/9.54/3.46，显式映射证据池 Pi 引用后的引用精确率为 36.96；69 项检查通过。[完整对比与逐题预算核对](docs/core_results/result_round_2.md)。

**η=40% 噪声数据（2026-12-04）：** Qwen3-8B 构造同一 50 题的候选库，GPT-6-Luna 子代理逐题审核锚点支持、每条改写忠实性与事实句相关性。400 条改写中 269 条通过、131 条拒绝；综合至少 5 条合格改写及原文逐字匹配后保留 21 题，echo/fabricated 各 21 条，另保留相同题号的干净对照。每题 20 篇原文加 13 篇噪声，按脚本取整后的实际 η=39.39%；仅循环复用审核通过的变体，原问题和参考答案不变。[配置](configs/stress_condambigqa_dev50_eta40.json)、[审核及过滤报告](data/stress/condambigqa_dev50_eta40_qwen3_luna_20261204/quality_report.json)。当前 70 项检查通过，数据尚未用于噪声 RAG 评测。

`build_data.stress` 保留原 `prepare/materialize` 流程，新增 `construct`（仅构造、等待外部审核）和 `filter --review-file`（按逐条审核结果过滤）入口；构造支持显式 `--device cpu --disable-thinking`。本轮使用 [候选库配置](configs/stress_condambigqa_dev50_banks_qwen3.json) 生成后，由指定子代理写入 `review/reviews.jsonl`，再按噪声配置过滤和物化；不调用 Qwen 自评。

**η=40% 七方法实跑（2026-12-04）：** 同一 21 题的 clean/echo/fabricated 三组均用当前配置和 Qwen3-8B 重新生成，4+4 worker 完成 441 条预测；CoN 有 1 条阶段失败计零。CAM 在 echo/fabricated 的答案 proxy F1 为 20.21/23.02，CF 为 19.86/20.19；CAM 的矛盾噪声降幅较小，重复噪声下额外收益不明显。63 个 CAM 实际最终 Prompt 均为 5 篇原文。[完整四项指标、分裂子集、同 Prompt 输出差异与成本](docs/core_results/result_round_3_eta40.md)。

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

研究草案见 [V2.2 方法文档](docs/CAM_RAG问题定义与方法定义_V2.2.md)；草案中的拟议语义核验和深度设置不等同于当前代码，当前实现以本节及 `configs/cam_rag.json` 为准。v1 实验、过期配置及旧 README 已移入本地 `backup/cam_rag_v1_20261201/`，不再用于 V2 续跑或结果主表。`results/` 保存本地 V2 开发输出。源码、配置、测试夹具、统计和研究文档上传 Git；原始数据、模型缓存、虚拟环境、实验结果、备份和本地开发历史不上传。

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
| `retrieval.py` | BGE 稠密 Top-M 候选池；默认 M=20，复用已给定候选原文。 |
| `method/claims.py` | 在原题绑定约束下联合抽取 `condition/answer/statement/sentence_ids/satisfies_all_constraints/constraint_violation`。条件必须来自原文，无额外条件时为空；Gate A 与逐 Claim 拒收保留。后端通过 passage-local sentence ID 恢复原始 `support_span`，不依赖模型重抄引句。 |
| `method/conflicts.py` | 答案归一化、数值/否定保护及 complete-link 等价聚类；按答案簇总质量做 log 平滑。每个 Claim 保留自己的局部条件，同答案不等于同条件。 |
| `method/abduction.py` | 按簇总权重选 Top-4 代表；单次联合对比其局部条件、答案及原文证据，归纳合法区分条件。输出每簇 `cluster_id/claim_id/condition` 及两两 `Conditional/Noise`；Gate B 本地结构/ID 校验与原冲突仲裁保留。不增加语义核验调用阶段。 |
| `method/splitting.py` | 2–4叉候选；锚点固定归属，其他 Claim 独立、互斥匹配条件；不能唯一归属者保留为 residual，并按父节点分布编码。只有正 MDL 净增益才分裂。 |
| `method/generation.py` | 路由后优先保留完整路径锚点，合法叶内及 residual 原文竞争剩余预算，全局按原文 ID 去重且最多 K=5 篇。最终使用原文证据池、Claim 级索引与一次生成。 |
| `method/pipeline.py` | 保留每阶段原始请求/响应、逐 Claim 拒收、关系校验、树与 residual、证据选择和实际调用成本；完整树未分裂时严格恢复原 Dense Top-K 与标准 Condition-First Prompt。 |

原始质量 `raw(u) = sigmoid(retrieval_score) * source_prior / claims_in_passage`；未提供来源先验时为1。答案簇质量为 `W_y = log2(1 + sum(raw(u)))`，再按比例分配到 Claim；权重不是真值概率。`Noise` 仅在簇质量差严格超过 `noise_weight_margin` 时移除较弱簇；未解决冲突保留。原题明确约束不可通过条件改写。

```text
L_data(m) = W(m) H(p_m)
L_model = log2(1 + sum(tokens(c_i))) + k - 1
DeltaL = L_data(parent) - sum(L_data(child_i)) - L_residual(parent distribution) - lambda * L_model
```

`tokens` 使用固定 Unicode 单词/标点计数。Claim 权重不在子节点重新归一化；residual 参与父分布编码，保持总质量守恒。没有原先的全簇强制归属、歧义 Claim 两侧各分一半的共享逻辑。

显式上下文与条件路径最高/次高相似度差小于0.05时保留全部叶；无显式上下文也保留全部叶。已验证完整路径的锚点原文先占预算，剩余候选按既有 `source_score`（缺省使用 BGE 分数）排序，原文在 Prompt 中按检索顺序列出。残余证据只有未能唯一归属，不被强行补写条件。

**严格退化：** 以完整树叶数判断，不以路由后叶数判断。未分裂时恢复仲裁前 Dense Top-K，使用标准 CF Prompt 与解析，不附加树/Claim/残余/冲突索引；分裂时保留任务适配及原 `unresolved_noise` 传递规则。分裂的 `[Pi]` 仅映射到实际证据池 `Fragment i`，策略为 `grounded-claim-path-index-selected-passage-aliases-v2`。

Claim、联合归纳、最终生成的模板和 Schema 均显式版本化；原有截断重试及一次联合 JSON 格式修复规则不变。Gate A/B 的模型自评、Schema 和句 ID 校验不构成独立语义正确性证明。V2.2 草案中的额外语义核验尚未加入主方法。

## 配置与后续运行入口

[configs/cam_rag.json](configs/cam_rag.json) 是当前默认 V2 配置：`cluster_sim_threshold=0.85`、`abduction_top_clusters=4`、`mdl_lambda=0.1`、`max_depth=1`。当前每批 10 段、每段最多 3 条声明和 4096/768/2048 tokens 的抽取/溯因/最终生成预算；声明上限可能截断条款覆盖，后续需验证。文档建议的 λ={0.05,0.1,0.2,0.4} 扫描尚未执行。v1 的 `max_abduction_pairs/max_cluster_pairs`、`generation_mode=per_leaf` 配置已移出活动目录，不做隐式兼容。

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

运行时保存 `run.json`、`predictions.jsonl`、`summary.json` 和 `scores.csv`。CAM 额外保存 `cam_trace`，记录 `method_version=v2`、答案簇、二向归因、`rejected_claims/rejected_attributions`、仲裁、完整树、路由及实际/逻辑调用数和 token。前端抽取、溯因成本必须计入总成本。`--cam-replay` 只复用 V2 中模型、端点以及阶段/Prompt/预算/发送 Schema/事后校验 Schema 全部一致且正常结束的请求，截断响应不复用；`--resume` 不能将旧协议结果混作 V2。

- ConditionalQA 保留官方 EM/F1、带条件评分及额外答案惩罚，条件引文映射回源 HTML 元素。
- CondAmbigQA 的 `proxy_*` 仅为词面诊断；`python -m cam_rag.condambigqa_geval` 是独立的显式 judge 入口，支持自定义交叉裁判与 `--compatible-judge --aggregation whole-output`；Qwen 裁判可加 `--disable-thinking`，本次已用 Llama 裁判。
- FaithEval 保留原生任务与严格/宽松关键词指标；关键词正确不等于语义验证。生成解析失败、截断均保留并计零，HTTP 错误直接报错。
- 基线失败恢复入口 `python -m cam_rag.recover` 保留，补跑结果必须标明预算/协议变化；不用于自动补跑 CAM 阶段。

```bash
python -m unittest discover -s tests -v
```

检查依赖本地已准备的真实基准文件。离线回归覆盖原文支撑、同段多答案、聚类保护、对数平滑、MDL 手算边界、父/子/残余质量守恒、仲裁、路由、真实历史响应解析，以及无网络的单次生成协议检查；编排测试使用脚本化阶段与固定向量，不验证嵌入或生成模型质量。离线检查不能代替模型验证。修复后的真实 50 题重放已完成，后端流程已执行，但该开发集代理比较不能替代语义裁判或独立测试。Windows 后台子进程继续统一复用 `cam_rag.runtime.hidden_process_options()`。
