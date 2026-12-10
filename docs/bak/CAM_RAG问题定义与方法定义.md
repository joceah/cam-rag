# CAM-RAG：问题定义、端到端 Pipeline 与工程修改对照

**Claim 级答案簇对比溯因（Cluster-Level Contrastive Abduction）与两段式香农熵 MDL 条件分裂**  
目标赛道：KDD 2027 Cycle 2 Research Track | 适用代码库：`joceah/cam-rag` | 版本：V2.1

---

## 一、核心研究问题与基准定位

### 1.1 核心研究问题：区分“合法的多条件并存”与“非法的高噪声冲突”

在真实知识库（维基百科、技术文档、社区攻略）的检索增强生成（RAG）中，模型检索回来的多篇文档经常针对同一个问题给出**互不相同的答案**。现有 RAG 系统频频翻车，根本原因在于无法区分导致答案分歧的两种截然不同的机制：

* **合法的多条件并存（Conditional Coexistence）**：看似冲突的答案，其实是在**共同满足原问题全部显式约束**的前提下，因不同隐含前提（如不同作品版本、不同时间节点、不同规则模式）而同时成立。系统必须「保留并分裂」出多个条件分支，而非强行二选一。
* **非法的噪声与越界冲突（Noise / Factual Contradiction）**：包括两类情况——① 多篇文档在完全相同的前提下给出互斥事实（造谣、回音室干扰）；② 候选事实本身违背了原问题的显式限定（范围偏移）。此时系统必须「拒绝分裂」，按可靠性过滤噪声或输出冲突拒答信号。

> **核心定位**：CAM-RAG 不是新的“底层检索器”，而是插在通用检索器（如 BGE / BM25）与最终大模型生成器之间的**「推理时条件化知识组织层（Inference-Time Conditional Organization Layer）」**。它在不增加最终生成阶段上下文预算（严格 $\le K$ 篇去重原文）的前提下，将宽候选池（Top-$M$）拆解为受约束校验的声明单元（Claim），通过答案簇对比溯因识别合法前提，并用两段式 MDL 准则决定建树分裂或剪枝去噪。

### 1.2 选定主基准与叙事分工

| 数据集 / 场景 | 典型问题与语料示例 | 现有方法失败原因 | CAM-RAG 的目标输出 |
| :--- | :--- | :--- | :--- |
| **CondAmbigQA**<br>（开放域多条件主基准） | 问：“Who played character X?” 文档 1（1998 动画版）说演员 A；文档 2（2015 电影版）说演员 B；其余 18 篇为无关或重复片段。 | Astute RAG / FaithfulRAG 强行二选一，漏掉合法版本；Condition-First 在多文档上下文中易漏抽隐含前提或受干扰。 | 识别出 `{演员 A, 演员 B}` 两个合法答案簇，溯因出「1998 动画版 vs. 2015 电影版」，经 MDL 校验后输出结构化条件分支与引文。 |
| **ASQA**<br>（长文本多视角歧义主基准） | 问：“When did the US break away from England?” 文档 1 提 1776 年《独立宣言》；文档 2 提 1783 年《巴黎条约》；其余为背景或重复段。 | Flat RAG / Astute RAG 往往只答单一日期导致 STR-EM 偏低；Condition-First 在长上下文盲抽易出现引用错配（Citation Precision 下降）。 | 抽取 `{1776, 1783}` 两个答案簇，溯因出「独立宣言 vs. 巴黎条约」，在 $\le K$ 篇去重证据池上生成带内联引文的多视角连贯长摘要（ALCE 协议：STR-EM + Citation Recall/Precision）。 |
| **FaithEval-Inconsistent**<br>（纯文档冲突负例防线） | 问：“某城市的人口是多少？” 文档 1 说“2023 年 100 万”；文档 2 说“2023 年 350 万”。（相同前提，纯事实矛盾） | 缺乏正则化的条件分裂方法会硬凑牵强理由（如“按文档 1 / 按文档 2”）产生大量 False-Split。 | 对比溯因判定为 `Noise`，MDL 拒绝分裂，输出冲突拒答信号（conflict）。 |
| **高噪声与回音室压测**<br>（$\eta \in \{0\%, 20\%, 40\%, 60\%\}$） | 在 CondAmbigQA / ASQA 中，将主流条件改写复制 5–8 倍形成回音室，并混入虚假声明与过时年份数据。 | Dense RAG 的 Top-5 被主流回音室占满，少数派消失；Chain-of-Note 逐段做笔记耗时且易受多数派误导。 | 前端 Top-20 捞出少数派 Claim，答案簇去重 + 对数平滑打破回音室，MDL 复杂度惩罚挡住低权造谣。 |

---

## 二、完整端到端 Pipeline 详解（6 步生命周期）

**Step 1：通用粗排检索（Retrieval）**  
直接复用通用检索器（如 `BAAI/bge-base-en-v1.5`），在前端取宽候选池 $E_{\text{cand}} = \text{Top-}M$（默认 $M=20$），防止少数派条件被多数派回音室挤出 Top-5。

**Step 2：查询约束声明抽取与归一化校验（Constrained Claim Extraction）**  
批量扫描 Top-$M$ 候选池，将直接回答原问题 $Q$ 的内容抽取为结构化声明单元 $u = (\text{passage\_id}, \text{answer\_text}, \text{support\_span})$，并执行两道前置过滤：
* **门控 A（问题硬约束核验）**：模型需先输出 `satisfies_all_constraints`（bool）与 `constraint_violation`，检验该事实是否**同时满足**原问题 $Q$ 的全部显式限定（实体、国籍、身份、赛事、时间限定等）。任一限定不满足（如问“英国女性温网冠军”，候选为澳大利亚选手或美网冠军）直接丢弃，不进入后续阶段。
* **两级归一化原文校验**：对 `support_span` 与原文段落同步做 `NFKC` 规范化、转小写、统一标点（引号/破折号）与空白符后判子串包含；未命中时启用 Token 召回率兜底（$\ge 0.85$ 且长度 $\ge 2$），防止因单双引号替换等格式差异误杀合法 Claim。

**Step 3：答案等价聚类与可靠性加权（Answer Clustering & Weighting）**  
使用本地 Embedding 模型（余弦相似度阈值 `0.85`，零 LLM 成本）将语义等价的合法 Claim 聚为去重答案簇 $Y = \{Y_1, \dots, Y_C\}$。为每条 Claim 计算可靠性权重 $\omega(u)$，并对同一答案簇内的高度重复文本做对数平滑降权，打破回音室刷票效应，同时将溯因复杂度从段落对压缩至答案簇代表对。

**Step 4：簇间冲突驱动对比溯因（Cluster-Level Contrastive Abduction）**  
若聚类后仅剩 1 个答案簇，直接跳过 Step 4–5 触发严格退化。若存在 $\ge 2$ 个答案簇，取簇代表原文成对送入 LLM，输出**二向归因** $r \in \{\text{Conditional}, \text{Noise}\}$ 与具体条件取值 $\Delta c = (c_a, c_b)$：
* **门控 B（约束违背最高优先级否决）**：溯因第一条硬规则为核对双方是否均严格满足 $Q$ 的全部显式限定；只要任一方违背原题限定，或属于相同前提下的事实矛盾/无合理前提差异，一律判为 `Noise` 拒绝分裂。
* 合理的时间/版本差异（如不同年份改编版）只要双方均满足 $Q$ 的约束，统一归入 `Conditional` 并输出具体取值，不再单设冗余的 `Temporal` 类别。

**Step 5：两段式香农熵 MDL 自适应建树（Two-Part MDL Splitting）**  
将通过溯因的 `Conditional` 提案送入建树器，基于香农熵计算两段式 MDL 净增益 $\Delta L$（见第三节），仅当 $\Delta L > 0$ 时执行分裂（最大深度 `max_depth = 2`）：
* **门控 C（严禁捞取树外段落）**：建树与软归属严格限定在通过 Step 2 校验的合法 Claim 集合内；每个叶节点关联的 `passage_id` 集合严格等于其内部合法 Claim 对应的原文并集，禁止用条件词 $\Delta c$ 去 Top-$M$ 候选池重新捞取未校验段落。

**Step 6：预算受限单次生成与任务适配（Budget-Constrained Single-Call Generation）**  
无论是否分裂，最终输入生成模型的去重原文严格控制在 **$\le K$ 篇**（默认 $K=5$），与所有基线保持完全公平的上下文预算：
* **分支 A — 未分裂（严格退化）**：优先保留成功抽出至少 1 条合法 Claim 的去重段落（按其最高 Claim 权重或原始检索分排序，截断至 $K$ 篇）；若不足 $K$ 篇，再用原始检索 Top-$K$ 顺序补齐，调用与基线对齐的单轮 Prompt 生成。
* **分支 B — 已分裂（保底轮询 + 证据池索引）**：
  1. *叶内打分*：段落 $p$ 在叶节点 $l$ 内的优先级取 $\max_{u \in U_l,\, \text{pid}(u)=p} \omega(u)$（禁止 `sum` 求和，防止包含多条杂乱信息的长段落霸榜）。
  2. *全局保底轮询（$\le K$ 篇）*：按叶节点总权重 $W(l)$ 降序排列（若叶数 $>K$ 则截断至 Top-$K$ 叶）。第一轮每叶保底取排名第 1 的段落加入全局去重集合 $S$（跨叶共享段落不重复占名额）；随后轮询各叶补齐未选段落直至 $|S| = K$ 或耗尽（总数不足 $K$ 时不强行塞入噪声段）。
  3. *Prompt 组织与任务输出适配*：统一采用**「去重证据池 `[P1]...[Pk]` + 分支索引」**格式单次调用 LLM——在 **CondAmbigQA** 上输出结构化条件分支 JSON 与引文；在 **ASQA** 上将各条件分支融合为连贯的自然语言长摘要并附句末内联引文（如 `[1][2]`），直接适配 ALCE 评测协议。

---

## 三、核心数学形式化定义（两段式香农熵 MDL）

设当前树节点 $m$ 包含的合法声明单元集合为 $U_m$，每个单元 $u \in U_m$ 属于答案簇 $y(u) \in Y$ 且具备可靠性权重 $\omega(u) > 0$。定义节点总权重 $W(m) = \sum_{u \in U_m} \omega(u)$，答案簇 $y$ 的加权经验分布 $p_m(y)$、香农熵 $H(p_m)$ 及数据编码长度 $L(D_m \mid m)$ 为：

$$p_m(y) = \frac{1}{W(m)} \sum_{u \in U_m,\, y(u)=y} \omega(u), \quad H(p_m) = -\sum_{y \in Y} p_m(y) \log_2 p_m(y), \quad L(D_m \mid m) = W(m) \cdot H(p_m)$$

给定溯因提案 $\Delta c = (c_1, c_2)$ 将 $U_m$ 划分为左右子节点 $m_1, m_2$，定义 MDL 净压缩增益 $\Delta L$ 为数据编码压缩量（加权互信息）减去条件谓词的模型编码代价：

$$\Delta L(m \to \{m_1, m_2\} \mid \Delta c) = \underbrace{\Big[ W(m)H(p_m) - W(m_1)H(p_{m_1}) - W(m_2)H(p_{m_2}) \Big]}_{\Delta L_{\text{data}} \ge 0} - \lambda \cdot L_{\text{model}}(\Delta c)$$

其中模型编码代价项为：

$$L_{\text{model}}(\Delta c) = \log_2\big(1 + |\text{tokens}(c_1)| + |\text{tokens}(c_2)|\big) + 1$$

**决策规则**：贪心选取使 $\Delta L$ 最大的提案 $\Delta c^*$；当且仅当 $\Delta L > 0$ 时执行分裂，否则停止。

**理论性质**：
1. $\Delta L_{\text{data}} = W(m)\cdot I(Y; \text{Split} \mid m) \ge 0$ 恒成立，且与 $L_{\text{model}}(\Delta c)$ 同处 $O(1)$ 比特量级；
2. 单条低权造谣 Claim 带来的数据压缩上界受限于 $\omega(u)\log_2(W(m)/\omega(u))$，天然跨不过惩罚项 $\lambda \cdot L_{\text{model}}(\Delta c)$；
3. 簇内重复文本采用对数平滑 $W_{\text{cluster}} = \log_2(1 + \sum \omega_{\text{raw}})$，防止回音室淹没少数派。

---

## 四、V2.1 工程落地与模块修改对照（`cam_rag/method/`）

| 模块 / 文件 | V2.0 原型暴露的痛点 | V2.1 正式落地设计 |
| :--- | :--- | :--- |
| **1. 声明抽取与校验**<br>(`claims.py`) | 逐字子串校验因单双引号差异误杀合法 Claim；无硬约束检查导致越界候选进入后续阶段。 | 新增 `satisfies_all_constraints` 门控 A；校验升级为 `NFKC` 归一化子串 + Token 召回率（$\ge 0.85$）兜底。 |
| **2. 答案聚类与加权**<br>(`conflicts.py`) | 已实现 Embedding 聚类与对数平滑权重。 | 保持 `cluster_sim_threshold=0.85` 与对数平滑，仅接收通过门控 A 的合法 Claim。 |
| **3. 对比溯因**<br>(`abduction.py`) | 存在冗余 `Temporal` 类别；模型易忽略原题约束，将越界候选按“不同年份”强行分裂。 | 精简为 `{Conditional, Noise}` 二向归因；将“违背原题显式限定判 Noise”设为最高优先级规则并配反例 few-shot。 |
| **4. MDL 建树**<br>(`splitting.py`) | 软归属可能受树外段落干扰；叶内段落排序易被多条低质 Claim 霸榜。 | 严禁捞取合法 Claim 之外的段落（门控 C）；叶内段落打分改为 `max` 权重。 |
| **5. 预算控制与生成**<br>(`generation.py`, `pipeline.py`) | 分裂后按叶取并集导致原文数波动（5–11 篇），与基线预算不对齐；不同数据集存在 Prompt 分叉。 | 分裂路径改为全局保底轮询（严格 $\le K$ 篇）+「去重证据池 + 分支索引」单次生成；统一冻结跨数据集 Prompt 版本；新增 ASQA 长摘要内联引文输出适配。 |

---

## 五、实验基线矩阵、底座配置与执行清单

### 5.1 统一实验底座与评测口径
* **统一底座**：检索器 `BAAI/bge-base-en-v1.5`；生成模型 `Qwen/Qwen3-8B`（`disable_thinking=true`, `temperature=0`, `top_k=5`, `pool_size=20`）。
* **主表指标优先级**：以**确定性硬指标**作为主表第一指标（CondAmbigQA 答案/条件/联合 F1、ASQA 的 STR-EM 与 Citation Recall/Precision、FaithEval 冲突识别准确率），交叉模型 G-Eval 作为辅助语义指标。

### 5.2 对比基线矩阵（含公平预算对照）

| 基线名称 | 来源 | 核心机制 | 与 CAM-RAG V2.1 的核心区别 |
| :--- | :--- | :--- | :--- |
| **Flat Dense RAG** (`Top-5` / `Top-20`) | 经典基线 | BGE 召回后直接单轮生成；`Top-20` 用于公平召回预算对照。 | `Top-5` 易被回音室淹没；`Top-20` 直接输入易受长上下文噪声干扰。 |
| **MMR** | 多样性基线 | 按向量不相似性惩罚已选文档。 | 易误杀词面高度重合但关键前提相反的条件反例。 |
| **Chain-of-Note (CoN)** | EMNLP 2024 | 逐段撰写阅读笔记评估相关性与真伪后再作答。 | 缺乏跨文档对比溯因与显式条件分裂机制。 |
| **Astute RAG** | ACL 2025 | 迭代整合内外知识可靠性，仲裁输出唯一答案。 | “二选一真假仲裁”范式，在多条件任务上抹杀合法分支。 |
| **FaithfulRAG** | arXiv 2025 | 抽取细粒度事实对齐识别冲突并通过反思消解。 | 默认冲突必有一假，不支持条件树分裂。 |
| **Condition-First** (`Top-5` / `Top-20`) | EMNLP 2025 | 单轮 Prompt 引导先枚举隐含条件再逐一作答。 | 缺乏约束门控与 MDL 正则，在纯冲突（FaithEval）和高噪声下显著退化。 |

### 5.3 下一步执行清单
1. **落地 V2.1 定向重构与 50 题回归（1 天）**：完成门控 A/B/C、归一化校验、$\le 5$ 篇保底轮询及统一 Prompt 冻结；在 CondAmbigQA + FaithEval 50 题开发集上重跑，确认 `evidence_ids <= 5` 且定向修复 Wimbledon / 第 1042 / 第 5 题，同时排查修复 CoN 在 FaithEval 上的解析失败问题。
2. **接入 ASQA 基准（1 天）**：接入 ASQA Dev 集（948 题，ALCE 口径），实现长摘要内联引文生成适配与 STR-EM / Citation Recall / Precision 评测脚本。
3. **补齐公平预算对照与消融变体（1 天）**：补跑 `Flat (Top-20)` / `Condition-First (Top-20)`，并设计消融实验（去掉约束门控、去掉 MDL 分裂仅做 Claim 抽取聚类生成）。
4. **全量实验与高噪声/回音室压测（3–4 天）**：冻结超参（`mdl_lambda=0.1`），全量跑完 **CondAmbigQA + ASQA + FaithEval-Inconsistent**（注意规避 50 题 dev 泄漏），并在 CondAmbigQA 与 ASQA 上跑通 $\eta \in \{0\%, 20\%, 40\%, 60\%\}$ 的高噪声与回音室压测曲线。