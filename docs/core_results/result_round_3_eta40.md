# Round 3：η=40% 噪声下的七方法匹配对照实验

记录日期：2026-12-04。使用审核后保留的同一 21 个原始问题，分别运行 clean、echo、fabricated 三组，每组七方法、每方法 21 题，共 441 条新预测。全部重新调用 Qwen3-8B，未重放旧结果。

## 1. 观察结论

在当前词面 proxy 口径下，CAM-RAG 的两条噪声轨道答案 F1 均为七方法最高。对 fabricated 矛盾噪声，相对最强基线 Condition-First 高 2.84 个百分点；相对自身 clean 下降 2.11 个百分点，小于 CF 的 4.50。对 echo 重复噪声仅高 CF 0.35 个百分点，且 CAM 的降幅 4.92 略大于 CF 的 4.82，没有显示明显的额外抗重复噪声收益。

CAM 不是所有抗噪指标最优：MMR 的 fabricated 答案 F1 降幅更小（0.39 个百分点），但绝对分数仅 13.60；MMR 的注入段落选择与引用比例也更低。结果支持本轮 CAM 的矛盾噪声优势，不能据此宣称一般性或统计显著的全面抗噪优势。

## 2. 共同设置

| 项目 | 设置 |
| --- | --- |
| 生成模型 / endpoint | `Qwen/Qwen3-8B` / `http://127.0.0.1:18524/v1` |
| 分组与样本量 | 同 21 题 × clean/echo/fabricated；63 条输入 × 7 方法 = 441 条预测 |
| 噪声比例 | 目标 η=40%；20 篇原文 + 13 篇注入文段，实际 η=39.39% |
| 候选 / 最终预算 | 共同 Top-M 上限 50，实际 clean 20 篇、加噪 33 篇；最终去重原文 Top-K=5 |
| 检索 | `BAAI/bge-base-en-v1.5`，revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`；MMR λ=0.5 |
| 生成 | temperature=0，关闭 thinking，最终 max_tokens=2048 |
| CAM | 当前 Prompt v7、显式 Pi 引用别名；`configs/cam_rag.json`，max_depth=2 |
| 论文基线 | `configs/baselines_mining_2048.json`；Astute 1 次迭代，Faithful 三个前置生成阶段各 2048 tokens |
| 并发与设备 | CAM 4 workers + 六基线共享 4 workers，最大总并发 8；CPU，每进程 4 个计算线程 |

所有参数在三组之间保持一致。原问题与参考答案不变，clean 采用相同 21 题的 20 篇原文；注入变体和审核结果固定后未根据下游得分改动数据或参数。

## 3. 答案 F1 与相对 clean 的变化

以下均为现有 token-overlap proxy，单位为百分数；变化单位为百分点，按未舍入值计算。失败输出留在每组 21 题分母中计零。

| 方法 | clean | echo | echo−clean | fabricated | fabricated−clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 16.68 | 15.20 | -1.48 | 15.11 | -1.57 |
| MMR | 13.99 | 13.38 | -0.61 | 13.60 | -0.39 |
| Chain-of-Note | 17.89 | 15.20 | -2.69 | 12.80 | -5.09 |
| Astute RAG | 10.83 | 11.94 | +1.12 | 8.93 | -1.89 |
| FaithfulRAG | 14.72 | 15.08 | +0.36 | 10.53 | -4.19 |
| Condition-First | 24.68 | 19.86 | -4.82 | 20.19 | -4.50 |
| CAM-RAG | 25.13 | 20.21 | -4.92 | 23.02 | -2.11 |

## 4. 两条噪声轨道的完整四项 proxy

五项普通/论文基线不显式输出 condition，条件与联合 F1 为结构性零，不能用这两项的领先证明 CAM 超过所有方法；CF 与 CAM 的条件输出契约可直接对照。

### echo

| 方法 | 答案 F1 | 条件 F1 | 联合 F1 | 引用精确率 | 输出失败 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 15.20 | 0.00 | 0.00 | 6.15 | 0 |
| MMR | 13.38 | 0.00 | 0.00 | 11.11 | 0 |
| Chain-of-Note | 15.20 | 0.00 | 0.00 | 6.47 | 0 |
| Astute RAG | 11.94 | 0.00 | 0.00 | 8.77 | 0 |
| FaithfulRAG | 15.08 | 0.00 | 0.00 | 7.67 | 0 |
| Condition-First | 19.86 | 7.57 | 2.35 | 5.20 | 0 |
| CAM-RAG | 20.21 | 8.16 | 2.54 | 10.65 | 0 |

### fabricated

| 方法 | 答案 F1 | 条件 F1 | 联合 F1 | 引用精确率 | 输出失败 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 15.11 | 0.00 | 0.00 | 26.59 | 0 |
| MMR | 13.60 | 0.00 | 0.00 | 24.21 | 0 |
| Chain-of-Note | 12.80 | 0.00 | 0.00 | 22.62 | 1 |
| Astute RAG | 8.93 | 0.00 | 0.00 | 18.06 | 0 |
| FaithfulRAG | 10.53 | 0.00 | 0.00 | 28.17 | 0 |
| Condition-First | 20.19 | 8.06 | 2.46 | 24.60 | 0 |
| CAM-RAG | 23.02 | 8.00 | 2.79 | 28.04 | 0 |

echo 中的注入文段是审核通过的忠实改写，引用它们并不天然构成事实错误；原 gold citation ID 仍指向原始 F 来源，所以 echo 引用精确率的大幅下降不能直接解释为事实可靠性下降。未执行 G-eval，本报告不是语义正确率或官方语义裁判结论。

## 5. 注入来源的选择与引用

下表为每题比例的宏平均；引用比例同时给出有效引用覆盖率，避免把不引用误读为成功过滤。

| 方法 | echo 选中注入段 | echo 引用注入段 | fabricated 选中注入段 | fabricated 引用注入段 | fabricated 引用覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | 83.81% | 90.08% | 54.29% | 33.33% | 100.00% |
| MMR | 16.19% | 46.03% | 9.52% | 6.35% | 100.00% |
| Chain-of-Note | 83.81% | 78.81% | 54.29% | 19.05% | 80.95% |
| Astute RAG | 83.81% | 80.48% | 54.29% | 9.52% | 52.38% |
| FaithfulRAG | 83.81% | 78.25% | 54.29% | 19.05% | 85.71% |
| Condition-First | 83.81% | 86.19% | 54.29% | 53.65% | 100.00% |
| CAM-RAG | 61.90% | 63.81% | 31.43% | 30.79% | 100.00% |

CAM 相对 CF 减少了两轨的注入来源选择与引用；MMR 更少选择重复/否定文段。Astute 的 fabricated 引用率低，但有效引用覆盖率仅 52.38%，需连同答案 F1 一起解读。注入段引用率是来源使用诊断，不是对每个回答的语义错误率标注。

## 6. 分裂路径与相同 Prompt 输出差异

| 分组 | 分裂题 | 与 CF 完全相同的最终 Prompt | 同 Prompt 题中原始输出逐字相同 | 分裂子集 CAM−CF 答案 F1 | 分裂子集对总体差值的贡献 | 同 Prompt 子集对总体差值的贡献 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 5/21 | 16/21 | 4/16 | +0.49 | +0.12 | +0.33 |
| echo | 7/21 | 14/21 | 11/14 | +0.85 | +0.28 | +0.06 |
| fabricated | 6/21 | 15/21 | 5/15 | +9.31 | +2.66 | +0.18 |

fabricated 的 6 道分裂题贡献了总体 +2.84 中的 +2.66 个百分点，表明本轮主要增益与分裂后的证据选择/组织路径相联系。另 15 道未分裂题的证据、最终 Prompt 和最终请求参数均与 CF 相同，但仅 5 道原始输出逐字相同，仍贡献 +0.18；因此这不是固定中间结果的单因素消融，不能把所有差异都归因于算法。

CAM 对 CF 的逐题答案 F1 胜/平/负为：clean 6/7/8，echo 7/11/3，fabricated 12/6/3。这里只做同一开发子集的描述性比较。

## 7. 调用开销、失败与预算核对

| 方法 | echo 平均返回调用数 | echo 平均总 tokens | fabricated 平均返回调用数 | fabricated 平均总 tokens |
| --- | ---: | ---: | ---: | ---: |
| Flat | 1.00 | 844 | 1.00 | 909 |
| MMR | 1.00 | 950 | 1.00 | 961 |
| Chain-of-Note | 1.00 | 1081 | 1.00 | 1113 |
| Astute RAG | 2.00 | 1159 | 2.00 | 1229 |
| FaithfulRAG | 4.00 | 3232 | 4.00 | 3339 |
| Condition-First | 1.00 | 1053 | 1.00 | 1158 |
| CAM-RAG | 6.00 | 10689 | 6.00 | 10051 |

CAM 的噪声路径为 4 次逐批抽取 + 1 次联合溯因 + 1 次最终生成，CF 为单阶段。上述 tokens 包括输入与输出，仅统计已保存且返回 usage 的响应；瞬断未返回的用量不在表内。

- 441 个输入×方法组合全部覆盖，无重复或遗漏；七方法每个分组均为 21 题。
- 440 条无输出错误；fabricated 第 1657 题的 Chain-of-Note 未按要求为全部 5 篇文档逐篇、有序输出阅读笔记，记一次阶段失败并计零。原始响应保留，未补跑筛选成功输出。全部保存行均无截断标记。
- 441 条最终选择的去重原文来源数均不超过 5。已逐题核对 CAM 的 63 个实际 tree_generation Prompt：全部恰好 5 篇，每篇原文只列一次；分裂预算未再突破 Top-K。

## 8. 产物

- [实验设置与完成状态](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/protocol.json)；[完整指标、来源诊断与预算明细](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/comparison.json)。
- [分组指标 CSV](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/scores.csv)；[441 条逐题指标与诊断](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/per_question.jsonl)。
- [六基线原始预测与阶段响应](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/baselines/predictions.jsonl)；[CAM 原始预测与全部阶段响应](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/cam/predictions.jsonl)。
- [六基线运行配置](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/baselines/run.json)；[CAM 运行配置](D:/cam-rag/results/noise_eta40_all7_qwen3_8b_20261204/cam/run.json)。
- [审核后固定的 63 条三组输入](D:/cam-rag/data/stress/condambigqa_dev50_eta40_qwen3_luna_20261204/data/all.jsonl)；[数据审核和过滤报告](D:/cam-rag/data/stress/condambigqa_dev50_eta40_qwen3_luna_20261204/quality_report.json)。
