# CAM-RAG

面向多条件、高噪声知识库的检索增强生成研究。当前实现公开基准数据管线、Flat Dense RAG / MMR / Condition-First 基线，以及 CAM-RAG 四阶段首版与失败响应恢复入口。

Git 仓库跟踪源码、配置、测试夹具、汇总统计和研究方案；完整数据集、论文附件、模型权重与缓存、虚拟环境、实验输出和本地开发历史不上传。文中 `data/` 与 `results/` 下的生成产物需在本地准备或运行后查看。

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

## 运行三条基线

```bash
# 真实检索与提示词检查：每个选定划分取前 2 条，不调用生成服务。
bash scripts/run_baselines.sh --prepare-only --limit 2 --output-dir results/retrieval-check

# 提供服务后执行生成。密钥通过环境变量传入，代码和结果均不保存密钥。
export CAM_RAG_BASE_URL="https://YOUR-SERVICE/v1"
export CAM_RAG_MODEL="YOUR-MODEL"
# 请通过自己的安全方式设置模型密钥环境变量，例如 MODEL_API_KEY。
bash scripts/run_baselines.sh --api-key-env MODEL_API_KEY --limit 2 --output-dir results/first-generation
# 无鉴权服务显式使用 --no-auth。
```

本机已验证的 vLLM 服务可使用以下参数；先在当前终端设置 `CAM_RAG_API_KEY`，密钥值不写入仓库：

```bash
export CAM_RAG_BASE_URL="http://127.0.0.1:18523/v1"
export CAM_RAG_MODEL="LLM-Research/Meta-Llama-3.1-8B-Instruct"
bash scripts/run_baselines.sh --api-key-env CAM_RAG_API_KEY \
  --max-tokens 2048 --limit 2 --output-dir results/local-llama-smoke
```

首次运行会将 BGE 模型下载到 `data/cache/models/`。Hugging Face 下载可使用 `HTTPS_PROXY`；`--proxy` 仅控制生成 API 的 HTTP 代理。默认 CPU 编码，可用 `--device cuda` 切换至已配置 CUDA 的 PyTorch。不会改动本机 PyTorch 安装。

本次全量在真实样本验证后改用 RTX 5070 Ti 的 FP32 编码：CUDA 版 `torch==2.10.0`、`torchvision==0.25.0` 安装于项目缓存 `data/cache/cuda-runtime/`，全局 Python 环境保持原样。实际前三题的九组选片均与 CPU 结果一致。使用该缓存启动新版本运行时，在 Git Bash 中显式设置运行库路径并指定设备：

```bash
export PYTHONPATH="$(python -c 'from pathlib import Path; print(Path("data/cache/cuda-runtime").resolve())')"
bash scripts/run_baselines.sh --api-key-env CAM_RAG_API_KEY --max-tokens 2048 \
  --workers 12 --device cuda --timeout 300 --connect-timeout 10 --connection-retries 12 \
  --output-dir results/baselines-v2-cuda
```

也可按 [PyTorch 官方 CUDA 安装说明](https://pytorch.org/get-started/locally/)在独立环境安装对应运行库，不需要使用缓存路径。运行设备和编码精度以 `execution_segments` 为准。

`run_baselines.sh` 默认选择 CondAmbigQA train、ConditionalQA dev、FaithEval 的三个 test；不设置 `--limit` 时使用这些划分的全部 7,277 条。前 N 条只是连通性检查，不是随机代表样本，也不用于结论性比较。每次指定新的 `--output-dir`，避免覆盖实验。

全量运行支持 `--workers` 并发生成，检索仍在主线程完成；输出顺序可不同，每个样本与方法由 ID 唯一定位。每条响应落盘，每完成 25 条刷新 `progress.json`、`summary.json` 和 `scores.csv`。服务中断后，加 `--resume` 跳过已保存结果，保留先前的模型失败计零记录；模型、提示词和预算参数须一致。可以显式切换编码设备和并发数，切换位置、设备、PyTorch 版本和编码精度会记录在 `run.json` 的 `execution_segments` 中。

```bash
bash scripts/run_baselines.sh --api-key-env CAM_RAG_API_KEY \
  --max-tokens 2048 --workers 8 --output-dir results/baselines-v2-cpu
# 同一运行中断后，在原命令末尾增加 --resume。
```

用户已于 2026-11-30 明确暂不执行 G-Eval，待后续部署其他评分模型；并要求先跳过 SituatedQA、不下载 19GB Wikipedia。当前全量范围为 CondAmbigQA、ConditionalQA、FaithEval 的上述五个划分，完成全部生成及非 judge 指标。

实测本地端口转发曾短暂拒绝连接或连接超时。HTTP 客户端按线程复用连接，本地地址默认直连；建立连接使用 `--connect-timeout 10`，生成/读取单独使用 `--timeout 300`。全量续跑显式使用 `--connection-retries 12`，对连接故障每 5 秒重连一次、最多 12 次；HTTP 错误及模型输出错误不因此重试，已保存响应不会重新生成。

三条方法共享同一 BGE 候选池和生成服务：

- **Flat Dense RAG**：按查询与证据的余弦相似度取 Top-K。
- **MMR**：先召回 Top-M，再按 `λ × relevance − (1−λ) × max_similarity_to_selected` 选择 Top-K。
- **Condition-First**：使用与 Flat 相同的检索结果，先生成条件再给条件化答案。CondAmbigQA 使用[官方原始提示](https://github.com/innovation64/CondAmbigQA/blob/a15dd40916ef03a5d72d3f9d33ddd1c1827ef1b3/experiment_code/core/utils.py)，保留最多三个条件的限制；其他基准使用适配该任务的提示词。

默认 `--top-k 5 --pool-size 20 --mmr-lambda 0.5`，BGE-base-en-v1.5 固定版本，查询添加官方 instruction，证据不添加 instruction，编码长度为 512 tokens。超过编码长度只影响向量编码；完整选中片段仍进入生成提示。生成温度 0、默认输出上限 `--max-tokens 1024`，本轮本地服务的小样本及全量运行均显式使用 2048。返回 `finish_reason=length` 时保存原始输出并记零分，在 `truncated` 列单独计数，其余样本继续执行；输入和输出预算由参数指定。Flat/MMR 在 CondAmbigQA 使用官方 no-condition 提示。

这里的 Flat/MMR 是**给定候选池内的稠密重排基线**；ConditionalQA 是给定网页内检索，FaithEval 是给定上下文内检索。Condition-First 使用共同 Top-K 预算；和直接提供全部 20 篇片段的官方运行设置不同。要考察全 20 篇上下文可显式设置 `--top-k 20 --pool-size 20`。

单独运行某个文件或方法：

```bash
python -m cam_rag.run --input data/normalized/conditionalqa/dev.jsonl \
  --methods flat mmr condition_first --prepare-only --limit 2 \
  --output-dir results/conditionalqa-check
```

为 SituatedQA 补充检索证据时，`--evidence-file` 接收 JSONL，每行使用已规范化的样本 ID 和真实检索片段：

```json
{"id":"situatedqa:temp:dev:0","evidence":[{"id":"wiki-passage-id","title":"source title","text":"retrieved source passage"}]}
```

该结构只说明接口，不是可用实验数据；证据文件必须来自外部检索，不能取自答案标注。运行时显式绑定：

```bash
python -m cam_rag.run --input data/normalized/situatedqa/temp/dev.jsonl \
  --evidence-file data/retrieved/situatedqa-temp-dev.jsonl \
  --prepare-only --limit 2 --output-dir results/situatedqa-check
```

## 结果与验证范围

准备模式保存 `run.json` 和 `requests.jsonl`，包含真实检索 ID、分数和提示词，不生成答案分数。生成模式保存 `predictions.jsonl`、`summary.json`、`scores.csv`，包含原始输出、结束原因、解析状态、token 用量、延迟及评测结果。原始全量使用首个 `{` 至末个 `}` 的旧解析协议；当前版本补充完整数组、数值答案、末尾唯一完整对象或明确最终答案标记的解析，仍拒绝有歧义的对象选择、内部语法错误及截断，也不补写缺失答案。ConditionalQA 的空答案提示已统一为对象内的空列表。解析器及提示版本记录于 `run.json`，新版不会续写旧协议实验目录，应另建目录或使用下面的恢复入口。未公开参考答案的样本不评分；HTTP 错误终止运行，连接故障重试须显式配置。

- ConditionalQA：使用官方单答案及条件匹配函数，保留 EM/F1、带条件的 EM/F1 和额外答案惩罚；以最大权匹配求出与官方全排列相同的最优值，避免模型过量生成分支时的阶乘级开销。Condition-First 输出 `condition_citations`，再映射回原 HTML 条件集合。
- CondAmbigQA：默认 `proxy_*` 是条件、答案词元重叠和引文精度诊断，使用一对一分支匹配并惩罚多余、遗漏分支；**不是官方 GPT-4o-mini G-Eval 指标**。下面的独立命令接入官方评分准则。
- SituatedQA：使用官方 DrQA/NFD 规范化的 EM；`any_context_EM` 仅为跨情境诊断，不替代指定时间、地点的 EM。未附语料时不能跑 RAG。
- FaithEval：unknown/conflict 的严格和宽松关键词准确率按官方 README 示例；反事实题报告答案文本或选项标签的规范化精确匹配。宽松关键词匹配本身存在误报风险，不能充当语义 judge。

CondAmbigQA G-Eval 是额外的 judge 步骤，显式运行后才会调用评分服务：

G-Eval 是生成完成后的“自动阅卷”：把问题、模型答案、参考答案和评分准则交给另一个大模型，判断语义上是否正确，而不是只看字面是否相同。[原始论文](https://aclanthology.org/2023.emnlp-main.153/)提出这类评分框架；CondAmbigQA 官方实现选用 GPT-4o-mini。当前用户已决定待新评分模型部署后再执行这个步骤，生成任务照常完成。

```bash
python -m cam_rag.condambigqa_geval \
  --predictions results/first-generation/predictions.jsonl \
  --base-url "https://YOUR-JUDGE-SERVICE/v1" \
  --judge-model gpt-4o-mini --api-key-env JUDGE_API_KEY \
  --limit 3 --output-dir results/first-geval
```

该入口固定 DeepEval 4.3.6，复用上游条件/答案评分步骤、贪心一对一匹配、Condition-First 的 0.3/0.5/0.2 权重及 no-condition 的 0.7/0.3 权重，并保存每对评分和理由。G-Eval 均值按已匹配分支计算，与 `proxy_*` 的补零分母不同；同时记录 `missing_branches` / `extra_branches`，不能把分支遗漏解释为零遗漏。生成错误及没有匹配的题记零。使用其他 `--judge-model` 属于自定义 judge 配置。服务需支持 GPT-4o-mini 的 [G-Eval 所需 logprobs](https://deepeval.com/integrations/models/openai)，否则报错，不替换为词元重叠分数。此入口尚待真实服务验证，不能视为已得到官方分数。

```bash
python -m build_data.validate
python -m unittest discover -s tests -v
```

原有 9 项数据检查加上 6 项 CAM-RAG 数学边界、路由、归因与真实模型解析回归检查，共 15 项。真实模型解析样例保存在 `tests/fixtures/real_llama_parse_failures.json`；NLI 和 LLM 的真实集成结果另存于 `results/`，不以纯数学单测代替集成验证。Windows 后台子进程统一复用 `cam_rag.runtime.hidden_process_options()` 隐藏控制台。

2026-11-30 已接通本地 `LLM-Research/Meta-Llama-3.1-8B-Instruct` 服务，完成五个证据齐备划分各前 2 题、三条方法共 **30 次生成**，输出上限 2048 tokens。28 条响应解析成功，另有 1 条截断（ConditionalQA dev:0 / Flat）和 1 条 JSON 内部语法错误（FaithEval counterfactual test:0 / Condition-First），均计零分；所有原始输出保留。真实运行中一题生成了 17 个分支，最大匹配按原公式评分并保留过量分支惩罚。

首批小样本[分表](results/llama31_8b_smoke_20261130/scores.csv)、[分组汇总](results/llama31_8b_smoke_20261130/summary.json)、[原始响应与解析结果](results/llama31_8b_smoke_20261130/predictions.jsonl)和[运行参数](results/llama31_8b_smoke_20261130/run.json)均已保存。这次运行验证了生成和评分流程，样本量不足以比较方法优劣。

2026-11-30 已完成上述三个基准预定评测划分的全量生成及非 judge 评分：CondAmbigQA train 2,000 题、ConditionalQA dev 285 题、FaithEval 三个 test 共 4,992 题，合计 **7,277 题 × 3 方法 = 21,831 条结果**。进程正常退出，`run.json` 与 `progress.json` 状态均为 `complete`。逐条核对全部输入与方法覆盖，无重复或遗漏；Flat 与 Condition-First 的证据序列逐题一致，15 组汇总和 39 行指标与原始结果重新汇总一致，真实空上下文样本的三条结果也已覆盖。637 条解析失败均保留并计零分，其中 229 条因输出截断失败。

全量[指标分表](results/llama31_8b_full_20261130/scores.csv)、[分组汇总](results/llama31_8b_full_20261130/summary.json)、[原始响应](results/llama31_8b_full_20261130/predictions.jsonl)及[运行参数与执行分段](results/llama31_8b_full_20261130/run.json)已保存。部分指标如下，全部按完整划分计算，单位为百分比：

| 基准 / 指标 | Flat | MMR | Condition-First |
| --- | ---: | ---: | ---: |
| CondAmbigQA / proxy answer F1 | 10.02 | 9.55 | 19.63 |
| ConditionalQA / F1 with conditions | 20.38 | 20.05 | 0.93 |
| FaithEval inconsistent / strict keyword accuracy | 37.80 | 37.80 | 68.33 |
| FaithEval counterfactual / answer or label EM | 38.70 | 39.00 | 50.20 |
| FaithEval unanswerable / strict keyword accuracy | 37.00 | 37.12 | 32.26 |

CondAmbigQA 的词元代理指标不能替代官方 G-Eval；FaithEval 的关键词指标也不是语义 judge。当前结果中 Condition-First 没有在所有任务上提升，尤其 ConditionalQA 和不可回答子集表现较差，不能据此宣称方法普遍优于 Flat/MMR。G-Eval 及 SituatedQA 按用户要求暂缓，本次未调用 judge，也未下载 Wikipedia 语料包。

## 失败响应恢复

原始 637 条失败已全部处理：**163 条离线恢复、474 条用同一 Llama 服务重新生成，剩余解析错误 0**。修复版 [scores.csv](results/llama31_8b_recovered_20261130/scores.csv)、[summary.json](results/llama31_8b_recovered_20261130/summary.json)、[predictions.jsonl](results/llama31_8b_recovered_20261130/predictions.jsonl) 仍覆盖 21,831 条；原始成功的 21,194 条逐条核对完全一致。原始目录保留；逐项操作与每次真实请求见 `recovery.jsonl`，补跑协议见 `recovery_run.json`。

离线恢复只兼容完整数组、数字转字符串、末尾唯一完整对象或明确最终答案标记，不补写截断内容、不依据参考答案选择候选。无法恢复的记录才请求服务，且只按解析状态重试，不按得分重试。[恢复入口](cam_rag/recover.py) 使用 vLLM 支持的 [JSON Schema 输出约束](https://docs.vllm.ai/en/latest/features/structured_outputs/)；首次输出预算 4,096 tokens，仍失败时使用 8,192，最多三次。答案最多 512 字符、条件最多 256 字符；CondAmbigQA Condition-First 最多 3 个分支，其他列表最多 32 个。本次 474 条均一次补跑完成。

```bash
python -m cam_rag.recover \
  --source-dir results/llama31_8b_full_20261130 \
  --output-dir results/another-recovery \
  --api-key-env CAM_RAG_API_KEY --workers 4 --max-tokens 4096 --max-attempts 3
# 中断后以相同参数增加 --resume。
```

修复版合并了原始成功响应和新协议补跑响应，其生成预算不完全统一；正式方法比较需要统一协议。解析成功只表示结构可用，答错的内容仍按原评测准则计分。该恢复入口用于三条基线；CAM-RAG 的阶段失败需要重新执行完整方法。

## CAM-RAG 方法首版

`--methods cam_rag --cam-config configs/cam_rag.json` 已接入原有入口，默认方法仍是三条基线。模块按研究方案分为：

| 阶段 | 实现 | 行为 |
| --- | --- | --- |
| 冲突发现与可靠性 | [conflicts.py](cam_rag/method/conflicts.py) | BGE 候选对软对齐、双向本地 NLI、共识可靠性权重 |
| 对比溯因 | [abduction.py](cam_rag/method/abduction.py) | Conditional / Temporal / Noise 三向归因、字面来源片段约束、时序归档与噪声仲裁 |
| MDL 条件分裂 | [splitting.py](cam_rag/method/splitting.py) | 加权冲突熵、复杂度惩罚、仅接受正净增益的二叉条件树 |
| 条件路由与生成 | [generation.py](cam_rag/method/generation.py) | 显式场景/时间/地点路由，欠指定问题按叶节点生成并绑定引用 |

[pipeline.py](cam_rag/method/pipeline.py) 编排各阶段；`cam_trace` 保存全部候选对分数、权重、原始溯因请求与响应、拒绝假设、排除证据、每个分裂的增益、路由分数和每个叶节点的请求。`usage` 汇总溯因与生成全部调用，不只统计最后一次生成。无效假设被拒绝且不触发证据淘汰；没有合法正增益提案时维持原节点。模型结构错误计零分并保留轨迹，HTTP 故障终止并可断点续跑。

本地 NLI 使用官方 [cross-encoder/nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base)，固定到 `00259490157750c3fb567a3570e0fcc827e0cee0`，约 738MB 权重缓存于 `data/cache/nli/`，使用原始 SentencePiece tokenizer、FP32 和 512-token 成对编码。对 Top-M 内所有证据对计算双向 NLI，完整矩阵用于熵和可靠性；语义相似度与矛盾阈值决定送往溯因的候选对。模型确认 NLI 是否误报，误报不进入噪声淘汰。

方案未完全定义的部分采用以下显式初版约定，属于可修订实现，不代表理论结论：

- 静态基准可靠性为 `ω_i = (1 + Σ_j entailment_ij) / (1 + Σ_j entailment_ij + Σ_j contradiction_ij)`，排除自身；若证据显式带 `source_reliability ∈ (0,1]`，再相乘。不读取 gold 或样本评测元数据。Noise 对仅在权重差大于 0.1 时淘汰较低者，平局保留双方。
- Conditional 的其余证据按条件向量最近邻分到两侧，来源锚点对固定分属两侧，其他相似度平局归第一侧。MDL 使用方案式 4–6，`len(Δc)` 为两条条件的词数总和；默认 `λ=0.1`、深度 2、每题最多 8 对溯因，详见 [配置](configs/cam_rag.json)。
- Temporal 的日期必须来自原文，支持年/月/日精度且顺序可验证。默认归档旧版本；显式历史日期保留对应旧证据，日期精度不足时保留双方，不猜测先后。
- `scenario/date/location` 才是绑定条件，反事实选择题选项不会触发路由。多叶答案不同且没有绑定条件时保留分条件答案；FaithEval 冲突任务输出 `conflict`，其他单答案任务不任意挑选一个叶节点。
- 每个叶节点最多提供 `--top-k` 篇证据，最多 `generation_max_tokens` tokens；溯因使用独立的 `abduction_max_tokens`。CAM-RAG 的总调用与上下文预算随树变化，不能直接声称与单次基线等成本。当前实现静态查询时构树，不含跨查询持久化记忆或流式更新服务。

```bash
# 沿用上文的模型服务和 API key 环境变量；CUDA 运行库路径也按上文设置。
bash scripts/run_cam_rag.sh --api-key-env CAM_RAG_API_KEY \
  --device cuda --workers 1 --limit 2 --timeout 300 --connect-timeout 10 \
  --connection-retries 12 --output-dir results/cam-first-check
```

首版明确只支持 `--workers 1` 的完整生成；BGE 与 NLI 共用指定设备，不会自动换成其他模型或假分数。`--prepare-only` 仍用于原有基线，CAM-RAG 的中间模型调用保存在完整运行轨迹中。G-Eval 与 SituatedQA 的真实语料实验仍按用户要求暂缓。

已完成五个证据齐备划分各前 2 题的真实端到端检查：共 10 题、25 次实际 LLM 阶段调用，解析失败和截断均为 0，另有 4 个无效假设被显式拒绝。轨迹与[检查结果](results/cam_rag_smoke_20261130/validation.json)保存在 `results/cam_rag_smoke_20261130/`。这些默认 Top-20 样本均未获得正 MDL 增益；另从实际运行中选取一对真实 ConditionalQA 证据，固定相同参数验证了增益约 0.793 的二叉分裂和显式场景路由，记录见 `results/cam_rag_pair_check_20261130/`。该双证据检查只验证模块操作，不是原基准完整上下文下的指标结果。

当前来源约束只保证引用片段字面来自原文，不保证其语义蕴含所生成的条件。真实检查中仍观察到模型使用含 “Before” 的片段支撑 “After” 条件等错误，路由的向量相似度也不能证明适用性；正 MDL 增益不能作为语义正确证明。CAM-RAG 首版尚未进行全量效果评测或证明优于基线，后续需要完善溯因语义校验、验证集调参与统一成本实验。G-Eval 入口已将 `cam_rag` 识别为条件化方法，但评分服务验证仍待用户后续部署。
