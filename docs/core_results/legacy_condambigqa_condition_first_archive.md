# CondAmbigQA / Condition-First 实验归档索引

归档日期：2026-12-09。研究主线已调整为异质证据冲突下的鲁棒 RAG，依据 `docs/CAM_RAG问题定义与方法定义_V2.3.md`（正文标记 V3.0）。下列数据、代码和结果原位保留，不继续运行、调参或优化；迁移验证使用独立的 RAMDocs 目录。

| 资源 | 已有位置 |
| --- | --- |
| CondAmbigQA 原始 / 规范化数据 | `data/raw/condambigqa/`、`data/normalized/condambigqa/` |
| 排除开发 50 题的 1,950 题实验 | `results/condambigqa_full_excl_dev50_qwen3_8b_20261204/` |
| 完整 CAM 的后续全量轨迹 | `results/condambigqa_full_excl_dev50_cam_current_20261208/` |
| 固定 50 题及 21 题三环境诊断 | `results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/`、`results/diagnostic_evidence_condition_v6_20261207/` |
| Oracle 与既有 NoTree 消融 | `results/oracle_condition_tree_fixed50_20261208/`、`results/cam_tree_ablations_20261208/` |
| 汇总报告 | 本目录 `result_round_1.md`、`result_round_2.md`、`result_round_3_eta40.md`、`results_full_condambigQA.md`、`results_full_condambigQA_split_cases.md` |
| 历史方法入口及配置 | `cam_rag/run.py`、`configs/cam_rag.json`、`scripts/cam_tree_ablations.py` |

归档采用索引和主线标记，避免移动文件导致旧轨迹相对路径失效。原版 CAM 的无分裂生成仍依赖 Condition-First 提示构造函数；首轮迁移仅保留该既有执行行为，不单独安排 Condition-First 实验。NoTree 复用其历史选择器，实际不消费 `excluded`；不能将其与完整 CAM 的差异全部归因于树。
