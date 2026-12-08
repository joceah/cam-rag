"""Rebuild and watch a seven-method CondAmbigQA experiment from saved predictions."""

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from cam_rag.baseline_report import METHODS, METRICS, SHARED
from cam_rag.evaluate import score
from cam_rag.method.generation import tree_prompt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_cam_prompt(row, example, top_k):
    trace = row["cam_trace"]
    calls = [call for call in trace["calls"] if call["stage"] == "tree_generation"]
    if not calls:
        return None
    ids = row["evidence_ids"]
    if len(calls) != 1 or len(ids) != len(set(ids)) or len(ids) > top_k:
        raise ValueError(f"Invalid final evidence budget: {row['id']}")
    prompt = calls[0]["prompt"]
    labels = re.findall(r"^Fragment ([0-9]+) - ", prompt, re.M)
    if labels != [str(i + 1) for i in range(len(ids))]:
        raise ValueError(f"Final prompt passages differ from selected IDs: {row['id']}")
    documents = {doc["id"]: doc for doc in example["evidence"]}
    chosen = [dict(documents[pid], retrieval_score=value)
              for pid, value in zip(ids, row["retrieval_scores"])]
    answers = {cluster["id"]: cluster["answer"] for cluster in trace["answer_clusters"]}
    conflicts = [{"cluster_pair": pair, "answers": [answers[cid] for cid in pair]}
                 for pair in trace["unresolved_noise"]]
    if tree_prompt(example, chosen, trace["branches"], conflicts) != prompt:
        raise ValueError(f"Final prompt does not match original passages: {row['id']}")
    return len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    root = args.run_root
    protocol = read_json(root / "protocol.json")
    manifest = read_json(Path(protocol["selection_manifest"]))
    selected = manifest["ids"]
    wanted = set(selected)
    excluded = set(read_json(Path(protocol["excluded_development_manifest"]))["ids"])
    if not selected or len(selected) != len(wanted) or wanted & excluded:
        raise ValueError("Selection must be unique and exclude the fixed development IDs")
    gold = {}
    with Path(protocol["source_file"]).open(encoding="utf-8") as source:
        for line in source:
            example = json.loads(line)
            if example["id"] in wanted:
                gold[example["id"]] = example
    if set(gold) != wanted:
        raise ValueError("Selected questions are missing from the original input")
    folders = [root / "cam", root / "baselines"]
    configs = [read_json(folder / "run.json") for folder in folders]
    common = {key: configs[0][key] for key in SHARED}
    if any(set(config["selected_ids"]) != wanted or
           {key: config[key] for key in SHARED} != common for config in configs):
        raise ValueError("Run selections or shared comparison parameters differ")
    keys = METRICS["condambigqa"]
    stats = {method: {"method": method, "label": label, "records": 0,
                     "output_errors": 0, "truncated_rows": 0,
                     "metric_sums": dict.fromkeys(keys, 0.0),
                     "logical_stage_requests": 0, "llm_calls": 0, "truncation_retries": 0,
                     "usage": dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 0)}
             for method, label in METHODS.items()}
    milestone_path = root / "cam_milestones.jsonl"
    previous = {}
    if milestone_path.exists():
        with milestone_path.open(encoding="utf-8") as source:
            previous = {item["completed"]: item for item in map(json.loads, source)}
    milestones, seen, evidence = [], set(), {}
    offsets = dict.fromkeys(folders, 0)
    prompt_counts = Counter()
    generated = splits = 0

    def consume(row, per_question, errors, milestone_file):
        nonlocal generated, splits
        rid, method = row["id"], row["method"]
        pair = rid, method
        if rid not in wanted or method not in METHODS or pair in seen:
            raise ValueError(f"Unexpected or duplicate result: {pair}")
        if row["dataset"] != "condambigqa":
            raise ValueError("This report expects CondAmbigQA predictions")
        expected = score(gold[rid], row["prediction"])
        if set(expected) != set(row["metrics"]) or any(
                abs(expected[key] - row["metrics"][key]) > 1e-12 for key in keys):
            raise ValueError(f"Saved scores differ from original references: {pair}")
        trace = row.get("cam_trace", row.get("baseline_trace", {}))
        if method == "cam_rag":
            count = check_cam_prompt(row, gold[rid], protocol["top_k"])
            if count is not None:
                generated += 1
                prompt_counts[count] += 1
            splits += int(trace.get("tree_leaf_count", 0) > 1)
        seen.add(pair)
        evidence[pair] = row["evidence_ids"]
        current = stats[method]
        current["records"] += 1
        current["output_errors"] += bool(row["prediction"]["parse_error"])
        current["truncated_rows"] += row["finish_reason"] == "length"
        current["logical_stage_requests"] += len(trace["calls"]) if "calls" in trace else 1
        for key in keys:
            current["metric_sums"][key] += row["metrics"][key]
        for key in ("llm_calls", "truncation_retries"):
            current[key] += row[key]
        for key in current["usage"]:
            current["usage"][key] += row["usage"][key]
        compact = {"id": rid, "method": method, "metrics": row["metrics"],
                   "parse_error": row["prediction"]["parse_error"], "evidence_ids": row["evidence_ids"]}
        per_question.write(json.dumps(compact, ensure_ascii=False) + "\n")
        if compact["parse_error"]:
            errors.write(json.dumps({"id": rid, "method": method, "error": compact["parse_error"],
                                     "finish_reason": row["finish_reason"]}, ensure_ascii=False) + "\n")
        n = current["records"]
        if method == "cam_rag" and (n % 100 == 0 or n == len(selected)):
            metrics = {key: current["metric_sums"][key] / n for key in keys}
            last = milestones[-1] if milestones else None
            milestone = {"completed": n, "expected": len(selected), "metrics": metrics,
                         "delta_percentage_points": {key: 100 * (metrics[key] - last["metrics"][key])
                                                     for key in keys} if last else None,
                         "model_output_errors": current["output_errors"], "generated": generated,
                         "prompt_passage_count_histogram": dict(prompt_counts), "budget_violations": 0,
                         "split_count": splits, "order": "saved_completion_order"}
            if n in previous:
                if any(abs(metrics[key] - previous[n]["metrics"][key]) > 1e-12 for key in keys):
                    raise ValueError(f"Previously recorded milestone differs: {n}")
            else:
                milestone_file.write(json.dumps(milestone) + "\n")
                milestone_file.flush()
                print("CAM_MILESTONE " + json.dumps(milestone), flush=True)
            milestones.append(milestone)

    def snapshot(state):
        summaries = [{key: value for key, value in current.items() if key != "metric_sums"} |
                     {"metrics": {key: current["metric_sums"][key] / current["records"]
                                  if current["records"] else None for key in keys}}
                     for current in stats.values()]
        return {"status": state, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "original CondAmbigQA native train; fixed development 50 excluded",
                "questions_per_method": len(selected), "expected_predictions": len(selected) * len(METHODS),
                "completed_predictions": len(seen), "model": common["model"],
                "top_k": protocol["top_k"], "pool_size": protocol["pool_size"],
                "metric_note": "Existing proxy metrics; G-eval not run. Output errors retained as zero.",
                "methods": summaries, "cam_generation_prompts": generated,
                "cam_prompt_passage_count_histogram": dict(prompt_counts), "cam_split_count": splits,
                "validation": dict.fromkeys(("excluded_development_ids", "duplicate_pairs", "score_mismatches",
                                             "budget_violations", "generated_prompt_reconstruction_mismatches"), 0),
                "milestones": milestones}

    save_json(root / "reporter_process.json", {"pid": os.getpid(), "module": "cam_rag.progress_report",
                                              "watch": args.watch, "poll_seconds": args.poll_seconds})
    with (root / "per_question.jsonl").open("w", encoding="utf-8", newline="\n") as per_question, \
            (root / "output_errors.jsonl").open("w", encoding="utf-8", newline="\n") as errors, \
            milestone_path.open("a", encoding="utf-8", newline="\n") as milestone_file:
        while True:
            for folder in folders:
                with (folder / "predictions.jsonl").open("rb") as source:
                    source.seek(offsets[folder])
                    while True:
                        before = source.tell()
                        line = source.readline()
                        if not line or not line.endswith(b"\n"):
                            offsets[folder] = before
                            break
                        consume(json.loads(line), per_question, errors, milestone_file)
                        offsets[folder] = source.tell()
            per_question.flush()
            errors.flush()
            state = read_json(root / "protocol.json")["status"]
            complete = all(current["records"] == len(selected) for current in stats.values())
            if state == "complete" and not complete:
                raise ValueError("Completed run has missing id/method pairs")
            result = snapshot("complete" if state == "complete" and complete else state)
            save_json(root / "status.json", result)
            with (root / "summary.csv").open("w", encoding="utf-8", newline="") as out:
                fields = ["method", "records", "output_errors", *keys, "logical_stage_requests", "llm_calls",
                          "truncation_retries", "prompt_tokens", "completion_tokens", "total_tokens"]
                writer = csv.DictWriter(out, fieldnames=fields)
                writer.writeheader()
                for current in result["methods"]:
                    writer.writerow({key: current[key] for key in fields if key in current} |
                                    current["metrics"] | current["usage"])
            if result["status"] == "complete":
                result["dense_evidence_differences_from_flat"] = {
                    method: [rid for rid in selected if evidence[rid, method] != evidence[rid, "flat"]]
                    for method in ("condition_first", "chain_of_note", "astute_rag", "faithful_rag")}
                save_json(root / "summary.json", result)
                print("COMPLETE " + str(len(seen)) + " saved predictions verified", flush=True)
                break
            if not args.watch:
                print(json.dumps({"status": result["status"], "completed": len(seen),
                                  "cam_generated_prompts_checked": generated,
                                  "prompt_passage_count_histogram": dict(prompt_counts)}), flush=True)
                break
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
