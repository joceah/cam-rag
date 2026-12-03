# Baseline 方法与复现边界

本仓库已实现 Flat、MMR、Chain-of-Note、Astute RAG、FaithfulRAG；原有 Condition-First 仍可选。所有方法先在每题提供的证据池内检索，不包含新的全库索引或检索器训练；不把参考答案送入模型。

| CLI 方法名 | 实现 | 生成阶段数（不含截断重试） |
| --- | --- | --- |
| `flat` | 归一化 BGE query/document 向量的余弦 Top-K，直接生成 | 1 |
| `mmr` | 同一 Dense Top-M 内，先选最相关文档，再最大化 `lambda * relevance - (1-lambda) * max_similarity_to_selected` | 1 |
| `chain_of_note` | 按文档顺序生成阅读笔记，评估相关性和可靠性，再综合作答；无相关证据时可用内部知识，均不足则拒答 | 1 |
| `astute_rag` | 不看外部证据生成最多一段内部知识；保留内/外来源，合并一致信息、分开冲突、过滤无关信息；按组提出候选及置信度并选择答案 | `t+1`，默认 2 |
| `faithful_rag` | Self-Knowledge → Self-Context → Self-Facts → 本地分块对齐 → Self-Think | 4 |

Flat/MMR 位于 `cam_rag/retrieval.py` 和 `cam_rag/prompts.py`，此次核查前已存在。三项新增方法位于 `cam_rag/baselines/`。

## 原方法依据

### Chain-of-Note

依据 [EMNLP 2024 原论文 §2.3、Appendix A.5](https://arxiv.org/html/2311.09210v2)。使用论文讨论的 **prompting/inference 版本**：每篇文档一条顺序笔记，区分直接回答、间接背景、无关且知识不足三种情况，在同一次自回归生成中产生笔记和答案。不是把文档单独摘要后丢失上下文，也不是普通 Chain-of-Thought。

论文同时报告 GPT-4 提示实验和用 10K GPT-4 样本微调 LLaMA-2-7B 的实验。本仓库不执行该训练，不含其微调权重；用 Qwen 等统一骨干比较时应标为 **CoN prompting**，不能声称复现微调版本的数值。`notes` 必须逐篇完整且顺序正确，否则保留为失败结果。

### Astute RAG

依据 [ACL 2025 原论文 Algorithm 1、§4.2–4.4、Appendix A](https://aclanthology.org/2025.acl-long.1476.pdf)。实现原算法的 `t` 次整合：前 `t-1` 次仅整合，最后一次合并整合与答案选择；默认 `t=1`、内部知识最多一段，恰为论文默认的两次调用。每次整合均保留初始上下文，后续迭代同时读取前一次整合，避免把迭代写成无来源的反复改答案。

外部证据以 `Fragment X [external retrieval]` 标记；生成知识标记为 `Internal 1 [model memory]`。每组保留原始来源编号，最终逐组生成候选和 `[0,1]` 置信度，由模型比较可靠性后作答。置信度不充当校准概率或真值标签。

### FaithfulRAG

依据 [ACL 2025 原论文 §4、Appendix B.5/D](https://arxiv.org/html/2506.08938v1) 以及 [官方仓库 XMUDeepLIT/Faithful-RAG](https://github.com/XMUDeepLIT/Faithful-RAG/tree/9181b1132f2f6548775e4f992a9a44fccdd018e9) 的 `pipeline.py`、`modules.py`、`prompts.py`。论文旧链接 `DeepLearnXMU/Faithful-RAG` 已迁移到该仓库。

1. **Self-Fact Mining** 三次独立生成。首先仅依据问题外化必要知识，再基于问题和这些知识生成约 100 词的背景，最后从背景抽取原子事实。三步均不读取检索证据，更不读取金标准；抽取结果允许没有事实，不以参考答案或外部片段代填。
2. **Contextual Knowledge Alignment** 使用论文默认 `all-MiniLM-L6-v2`，独立于共享的 BGE 检索器。NLTK Punkt 按句切分，再按 20 词预算组合完整句；超过预算的单句整体保留。每个 self-fact 选余弦 Top-5 文本块，按分数合并排序、文本去重，保留全局 Top-5。使用归一化、无 query 前缀的 embedding；不是把问题向量替代 self-facts。引用仍映射至原始 Fragment，不生成虚假的来源。
3. **Self-Think** 同时读取对齐出的**外部原文块**和完整原始上下文。先依据对齐文本形成初答、检查充分性与知识差异，不足时从原上下文补充并综合推理。对应官方 `normal_cot` 路径及论文的 think/reason 流程，在一次最终调用中完成；不额外训练、修改解码或调用真值判断器。

对官方实现的局部修正：不保留首句超过词预算时产生的空块；按原始证据边界分块，不把相邻文档拼成同一块；事实以 JSON 字符串列表传递，保留事实中的数字和日期。原仓库用正则抽取编号列表，可能截断这些数字。这些改动不改变事实对齐及最终完整上下文推理的流程。

## 本项目统一实验适配

- 三项新增方法均使用与 Flat 相同且顺序一致的 Dense Top-K。模型、检索器、Top-K 和最终输出预算由运行参数控制；这不是原论文各自检索语料和模型下的整套数值复现。Astute 原实验的反向文档呈现未采用，以维持本项目统一证据顺序。
- 提示词按原方法语义重新编写，最终输出采用现有任务 JSON。CoN 的笔记、Astute 的来源分组和候选、FaithfulRAG 的全部中间结果记录在 `baseline_trace`。FaithEval 维持原生 `unknown/conflict/counterfactual` 规则；CondAmbigQA 最多三个答案；ConditionalQA 保留条件引文，但不追加 Condition-First 前置步骤。
- ConditionalQA 全部七种方法共享额外前提规则：只有答案依赖用户场景未提及的前提时才填 `condition_citations`，只允许 `Fragment X` 编号，无额外条件必须为 `[]`；Flat/MMR 同步显式输出该字段，CF 保留自身前置步骤和输出结构。论文基线协议为 `paper-inference-json-first-object-v3`，与其余运行路径统一使用 `first-complete-json-object-v2`：取首个完整对象后校验字段，不因尾随文本或多余对象拒收，也不跳过首对象去选择后面的答案；截断、缺失笔记和非法字段仍判失败。旧实验结果不改写。
- 默认参数在 `configs/baselines.json`；FaithfulRAG 使用固定 MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`。预算：Faithful 挖掘每阶段 1000、Astute 内部生成/中间整合 1024；最后阶段均用 `--max-tokens`，默认 2048。多阶段方法总预算高于单调用方法，应报告完整成本。
- 新增 ConditionalQA/FaithEval-Inconsistent 各 50 题开发实验显式使用 `configs/baselines_mining_2048.json`，所有题的 Faithful 挖掘预算统一为 2048；该变体和原 1000-token 配置分别保存。
- `stage_requests` 统计算法生成阶段，`llm_calls` 统计全部实际生成请求，`usage` 合计所有阶段及客户端截断重试。只在截断时沿用仓库统一的一次重试策略；中间 JSON 无效或重试后仍截断时保存错误并计零，HTTP/连接错误直接中止，不偷偷退化成 Flat。空 self-facts 或空上下文会明确留下空对齐结果，最终仍接收完整原上下文。
- 旧的默认 `flat mmr condition_first` 保持不变；新增方法需显式选择。`--prepare-only` 运行真实检索，但对多阶段方法仅保存第一个请求，后续依赖模型结果，不伪造中间输出。`--resume` 核对方法协议和配置；`cam_rag.recover` 仅处理旧单调用基线，不绕过新方法的笔记/阶段校验。

## 运行

```bash
pip install -r requirements.txt
# 一次性准备 FaithfulRAG 的句子切分资源；模型权重由固定 revision 加载。
python -m nltk.downloader -d data/cache/nltk punkt_tab

# 通过环境变量设置模型地址、模型名及密钥，沿用现有模型配置。
bash scripts/run_baselines.sh \
  --methods flat mmr chain_of_note astute_rag faithful_rag \
  --baseline-config configs/baselines.json \
  --api-key-env MODEL_API_KEY --disable-thinking \
  --max-tokens 2048 --output-dir results/five-baselines --device cpu

# 仅检查真实检索和初始请求，不联系生成模型。
bash scripts/run_baselines.sh \
  --methods flat mmr chain_of_note astute_rag faithful_rag \
  --prepare-only --limit 1 --output-dir results/five-baselines-prepared
```

需要改变 Astute 迭代次数或对齐参数时，提供另一个显式 JSON 配置；不要在同一续跑目录中修改协议。生成验证只核查所运行样本和流程，不能代替独立测试集的效果评估。

## 本轮验证（2026-12-02）

- `python -m unittest discover -s tests -v`：55 项通过，包含真实数据输入上的泄漏检查、来源编号、CoN 笔记完整性、Astute 迭代依赖、Faithful 阶段顺序/分块/对齐，以及截断成本；脚本化调用检查不代表模型质量。
- 三个主线基准各首题、五项方法共 15 条真实 BGE 检索记录：三项新增方法的证据编号与 Flat 完全一致；MMR 在前两题产生不同选段。NLTK/MiniLM 也已用真实证据句核对分块和对应来源。
- 同三题使用 Qwen3-8B、关闭 thinking、最终预算 2048、默认方法配置完成 15 条真实生成，格式/阶段错误为 0；共 27 个算法生成阶段、28 次实际请求、22,807 tokens。FaithfulRAG 的一条 Self-Knowledge 首次截断，按统一策略重试后正常完成，全部成本已计入。续跑跳过全部 15 条，未重复生成。

| 方法 | 结果数 | 生成阶段 | 实际请求 | 总 tokens |
| --- | ---: | ---: | ---: | ---: |
| Flat | 3 | 3 | 3 | 2239 |
| MMR | 3 | 3 | 3 | 1925 |
| CoN prompting | 3 | 3 | 3 | 3212 |
| Astute RAG (`t=1`) | 3 | 6 | 6 | 3536 |
| FaithfulRAG | 3 | 12 | 13 | 11895 |

已查看实际笔记、来源分组、Self-Facts、对齐块及最终答案。FaithfulRAG 在 FaithEval-Inconsistent 首题返回 `Sky`，未遵循题目的 `conflict` 规则；这是观察到的语义错误，不能以格式成功宣称答案全对。`t>1` 的 Astute 流程目前只做了脚本化调用验证。此次检查不构成原论文效果复现或正式性能实验。

本地产物：`results/five_baselines_prepared_20261202/`、`results/five_baselines_qwen3_8b_smoke_20261202/`（遵循仓库规则，不提交结果目录或密钥）。
