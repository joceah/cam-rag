"""Combine saved development-set runs without making generation or judge requests."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

METHODS = {
    "flat": "Flat", "mmr": "MMR", "chain_of_note": "Chain-of-Note (prompting)",
    "astute_rag": "Astute RAG", "faithful_rag": "FaithfulRAG",
    "condition_first": "Condition-First", "cam_rag": "CAM-RAG",
}
METRICS = {
    "condambigqa": ("proxy_answer_f1", "proxy_condition_f1", "proxy_joint_f1", "proxy_citation_precision"),
    "conditionalqa": ("EM", "EM_with_conditions", "F1", "F1_with_conditions"),
    "faitheval": ("strict_keyword_accuracy", "relaxed_keyword_accuracy"),
}
DATASET_LABELS = {"condambigqa": "CondAmbigQA", "conditionalqa": "ConditionalQA",
                  "faitheval": "FaithEval-Inconsistent"}
METRIC_LABELS = {"proxy_answer_f1": "答案 F1", "proxy_condition_f1": "条件 F1",
                 "proxy_joint_f1": "联合 F1", "proxy_citation_precision": "引用精确率",
                 "EM": "EM", "EM_with_conditions": "EM（含条件）", "F1": "F1",
                 "F1_with_conditions": "F1（含条件）", "strict_keyword_accuracy": "严格关键词准确率",
                 "relaxed_keyword_accuracy": "宽松关键词准确率"}
METRIC_DESCRIPTIONS = {
    "condambigqa": "现有 token-overlap proxy 指标，不是 G-eval 或语义正确率。",
    "conditionalqa": "ConditionalQA 原生 EM/F1 及带条件版本，沿用现有官方口径对齐与额外答案惩罚。",
    "faitheval": "当前 FaithEval-Inconsistent 严格/宽松关键词评分；关键词命中不等于语义正确。",
}
SHARED = ("model", "disable_thinking", "top_k", "pool_size", "mmr_lambda", "embedding_model",
          "embedding_revision", "max_tokens", "client_retry_policy", "response_parser")


def collect(runs, selected):
    rows, sources = {}, []
    common = None
    for directory in runs:
        config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if config["status"] != "complete" or set(config["selected_ids"]) != set(selected):
            raise ValueError(f"Run must be complete and use exactly the selected IDs: {directory}")
        protocol = {k: config[k] for k in SHARED}
        if common is None:
            common = protocol
        elif protocol != common:
            different = [k for k in SHARED if protocol[k] != common[k]]
            raise ValueError(f"Comparison parameters differ at {directory}: {different}")
        sources.append({"directory": str(directory), "config": config})
        with (directory / "predictions.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["id"], row["method"]
                if row["method"] not in METHODS or row["id"] not in selected:
                    raise ValueError(f"Unexpected result: {key}")
                if key in rows:
                    raise ValueError(f"Duplicate saved result: {key}")
                metrics = METRICS[row["dataset"]]
                if set(row["metrics"]) != set(metrics):
                    raise ValueError(f"Unexpected saved metric set: {key}")
                rows[key] = row
    expected = {(rid, method) for rid in selected for method in METHODS}
    if set(rows) != expected:
        raise ValueError(f"Incomplete comparison: {len(expected - set(rows))} missing id/method pairs")
    if len({(r["dataset"], r["subset"], r["split"]) for r in rows.values()}) != 1:
        raise ValueError("Generate a separate report for each native dataset split")
    return rows, sources, common


def method_summary(method, rows):
    metrics = METRICS[rows[0]["dataset"]]
    stages = 0
    history = [attempt for row in rows for attempt in row.get("regeneration_history", [])]
    for row in rows:
        trace = row.get("baseline_trace", row.get("cam_trace", {}))
        stages += len(trace["calls"]) if "calls" in trace else 1
    stages += sum(attempt["logical_stage_requests"] for attempt in history)
    attempts = [*rows, *history]
    return {"method": method, "label": METHODS[method], "records": len(rows),
            "output_errors": sum(bool(r["prediction"]["parse_error"]) for r in rows),
            "truncated_rows": sum(r["finish_reason"] == "length" for r in rows),
            "logical_stage_requests": stages, "llm_calls": sum(r["llm_calls"] for r in attempts),
            "truncation_retries": sum(r["truncation_retries"] for r in attempts),
            "usage": {k: sum(r["usage"][k] for r in attempts)
                      for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "metrics": {k: mean(r["metrics"][k] for r in rows) for k in metrics},
            "mean_answer_branches": mean(len(r["prediction"]["answers"]) for r in rows),
            "explicit_condition_output": method in ("condition_first", "cam_rag"),
            "regenerated_records": sum(bool(r.get("regeneration_history")) for r in rows),
            "previous_failed_attempts": len(history),
            "g_eval": None}


def apply_regenerations(rows, directories, common, sources):
    """Replace failed pairs only; retain earlier costs and source paths per pair."""
    changes = []
    for directory in directories:
        config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if config["status"] != "complete" or {k: config[k] for k in SHARED} != common:
            raise ValueError(f"Regeneration must be complete and match comparison parameters: {directory}")
        seen = set()
        with (directory / "predictions.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["id"], row["method"]
                if key not in rows or key in seen or not rows[key]["prediction"]["parse_error"]:
                    raise ValueError(f"Regeneration must replace an existing failed pair exactly once: {key}")
                if row["evidence_ids"] != rows[key]["evidence_ids"]:
                    raise ValueError(f"Regeneration evidence differs: {key}")
                previous = rows[key]
                previous_source = previous.get("regeneration_source_run") or next(
                    s["directory"] for s in sources if row["method"] in s["config"]["methods"])
                previous_config = next(s["config"] for s in sources if s["directory"] == previous_source)
                previous_settings = previous_config.get("baseline_settings", {})
                setting_changes = {k: {"previous": previous_settings.get(k), "regenerated": value}
                                   for k, value in config.get("baseline_settings", {}).items()
                                   if previous_settings.get(k) != value}
                trace = previous.get("baseline_trace", previous.get("cam_trace", {}))
                prior = {k: previous[k] for k in ("usage", "llm_calls", "truncation_retries", "finish_reason")}
                prior.update(source_run=previous_source, error=previous["prediction"]["parse_error"],
                             logical_stage_requests=len(trace["calls"]) if "calls" in trace else 1)
                row["regeneration_history"] = [*previous.get("regeneration_history", []), prior]
                row["regeneration_source_run"] = str(directory)
                rows[key] = row
                seen.add(key)
                changes.append({"id": row["id"], "method": row["method"], "source_run": str(directory),
                                "previous_error": prior["error"], "new_error": row["prediction"]["parse_error"],
                                "baseline_setting_changes": setting_changes})
        expected = {(rid, method) for rid in config["selected_ids"] for method in config["methods"]}
        if seen != expected:
            raise ValueError(f"Incomplete regeneration results: {directory}")
        sources.append({"directory": str(directory), "config": config, "role": "failure_regeneration"})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--regenerations", type=Path, nargs="+", default=[],
                        help="Ordered reruns replacing failed pairs; previous attempts remain in cost accounting")
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.ids_file.read_text(encoding="utf-8"))
    selected = manifest["ids"]
    if not selected or len(set(selected)) != len(selected):
        parser.error("The manifest must contain unique, nonempty IDs")
    rows, sources, common = collect(args.runs, selected)
    changes = apply_regenerations(rows, args.regenerations, common, sources)
    first = next(iter(rows.values()))
    dataset, subset, split = first["dataset"], first["subset"], first["split"]
    metrics = METRICS[dataset]
    summaries = [method_summary(m, [rows[rid, m] for rid in selected]) for m in METHODS]
    evidence_differences = {
        m: [rid for rid in selected if rows[rid, m]["evidence_ids"] != rows[rid, "flat"]["evidence_ids"]]
        for m in ("chain_of_note", "astute_rag", "faithful_rag", "condition_first")}
    errors = [{"id": rid, "method": method, "error": row["prediction"]["parse_error"],
               "finish_reason": row["finish_reason"]}
              for (rid, method), row in rows.items() if row["prediction"]["parse_error"]]
    result = {"status": "complete", "scope": "fixed development set; no new judge requests",
              "dataset": dataset, "subset": subset, "native_split": split,
              "metric_description": METRIC_DESCRIPTIONS[dataset],
              "ids_file": str(args.ids_file), "questions_per_method": len(selected),
              "records": len(rows), "common_protocol": common,
              "g_eval_status": "deferred_by_user_for_all_seven_methods",
              "dense_evidence_differences_from_flat": evidence_differences, "methods": summaries,
              "regenerated_pairs": changes,
              "transport_timeouts_excluded": any(s["config"].get("transport_interruption") for s in sources)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    def save_json(name, data):
        (args.output_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_json("summary.json", result)
    save_json("provenance.json", {"manifest": manifest, "source_runs": sources})
    save_json("output_errors.json", errors)
    with (args.output_dir / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for rid in selected:
            for method in METHODS:
                out.write(json.dumps(rows[rid, method], ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.csv").open("x", encoding="utf-8", newline="") as out:
        fields = ["method", "records", "output_errors", "truncated_rows", *metrics,
                  "logical_stage_requests", "llm_calls", "truncation_retries",
                  "prompt_tokens", "completion_tokens", "total_tokens", "mean_answer_branches"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({**{k: summary[k] for k in fields if k in summary},
                             **summary["metrics"], **summary["usage"]})
    text = [f"# {DATASET_LABELS[dataset]} 七方法开发集对比", "",
            f"固定清单：`{args.ids_file}`，每种方法 {len(selected)} 题，共 {len(rows)} 条。"
            f"原始 split 为 `{split}`，本次仅作开发验证。运行来源与预算见下方记录。", "",
            "## 自动指标", "", METRIC_DESCRIPTIONS[dataset]
            + "数值乘以 100；解析/阶段错误保留并计零。未调用额外 LLM 裁判。", ""]
    if "sampled_answerability" in manifest:
        counts = manifest["sampled_answerability"]
        text += [f"均匀抽样实际构成：有答案 {counts.get('answerable', 0)} 题，"
                 f"不可回答 {counts.get('unanswerable', 0)} 题。", ""]
    text += ["| 方法 | 题数 | 输出错误 | " + " | ".join(METRIC_LABELS[k] for k in metrics) + " |",
             "| " + " | ".join(["---", "---:", "---:", *["---:" for _ in metrics]]) + " |"]
    for summary in summaries:
        values = [f"{100 * summary['metrics'][k]:.2f}" for k in metrics]
        if dataset == "condambigqa" and not summary["explicit_condition_output"]:
            values[1:3] = [v + "*" for v in values[1:3]]
        text.append(f"| {summary['label']} | {summary['records']} | {summary['output_errors']} | " + " | ".join(values) + " |")
    if dataset == "condambigqa":
        text += ["", "* 五项普通/论文基线不显式输出 condition 字段，条件和联合 proxy 的零值受输出格式约束，"
                 "不能据此判断其条件理解能力。旧 CAM/CF 的 G-eval 分数不混入这张未完成统一裁判的表。"]
    if dataset == "conditionalqa":
        text += ["", "含条件指标使用 condition_citations 映射到原始条件片段。当前 Flat/MMR 提示词未显式要求该字段，"
                 "其余方法沿用各自输出适配；该列也受输出格式影响，应与答案 EM/F1 分开解释。"]
    text += ["", "## 生成成本（含全部阶段与截断重试）", "",
             "| 方法 | 累计生成阶段 | 实际请求 | 截断重试 | 输入 tokens | 输出 tokens | 总 tokens |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for summary in summaries:
        text.append(f"| {summary['label']} | {summary['logical_stage_requests']} | {summary['llm_calls']} | "
                    f"{summary['truncation_retries']} | {summary['usage']['prompt_tokens']} | "
                    f"{summary['usage']['completion_tokens']} | {summary['usage']['total_tokens']} |")
    if changes:
        text += ["", f"本报告纳入 {len(changes)} 次用户要求的失败样本重生成：指标使用各题最新输出，"
                 "成本包含被替换的失败尝试和全部补跑。原始预测保留在来源目录，"
                 "合并预测中的 regeneration_history 保存历史错误和耗费。", ""]
        for change in changes:
            for key, values in change["baseline_setting_changes"].items():
                text.append(f"- {METHODS[change['method']]} `{change['id']}`："
                            f"`{key}` 从 {values['previous']} 调整为 {values['regenerated']}。")
        text.append("")
    if result["transport_timeouts_excluded"]:
        text += ["按用户要求，网络超时不计入 token 用量；累计成本仅统计实际返回的 API usage。", ""]
    text += ["", "## 协议与来源", "", f"- 模型：`{common['model']}`；thinking 关闭：`{common['disable_thinking']}`；"
             f"Top-K={common['top_k']}，Top-M={common['pool_size']}，最终预算 {common['max_tokens']} tokens。",
             f"- 检索模型：`{common['embedding_model']}`，revision `{common['embedding_revision']}`。",
             f"- 截断规则：`{common['client_retry_policy']}`。", "- 所有七项方法的 G-eval 均标记为待评，本报告未调用裁判。",
             "- CoN 为 prompting 版本；Astute 迭代次数及 Faithful 对齐参数见新运行的 run.json。"
             "CAM 使用已完成的既有配置。"]
    for source in sources:
        config = source["config"]
        detail = f"；CAM λ={config['cam_settings']['mdl_lambda']}" if "cam_settings" in config else ""
        if "cam_prompt_version" in config:
            detail += f"；CAM Prompt=`{config['cam_prompt_version']}`"
        if "faithful_rag" in config["methods"] and "baseline_settings" in config:
            detail += f"；Faithful 挖掘预算={config['baseline_settings']['faithful_mining_max_tokens']}"
        text.append(f"- 来源 `{source['directory']}`：方法 `{', '.join(config['methods'])}`，"
                    f"题数={len(config['selected_ids'])}，device={config['device']}，workers={config['workers']}{detail}。")
    text += ["- 墙钟耗时受设备、并发和服务负载影响；本报告比较实际调用数与 token 用量。", "",
             "与 Flat 相比的 Dense 证据编号不一致题数：", ""]
    text += [f"- {METHODS[m]}：{len(ids)} / {len(selected)}。" for m, ids in evidence_differences.items()]
    text += ["", "合并的 `predictions.jsonl` 保留全部七种方法的原始响应和追踪，"
             "`provenance.json` 保存题号和源配置；`output_errors.json` 列出失败题。"
             "这些产物可供后续独立执行 G-eval。", ""]
    (args.output_dir / "report.md").write_text("\n".join(text), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
