"""Report frozen synthetic stress curves without changing native score rules."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from cam_rag.method.splitting import leaves


def citation_stats(row, example):
    known = {d["id"] for d in example["evidence"]}
    injected = set(example["stress_metadata"]["injected_ids"])
    cited = {identifier for a in row["prediction"]["answers"]
             for field in ("evidence_ids", "condition_evidence_ids") for identifier in a.get(field, [])}
    valid = cited & known
    selected = set(row["evidence_ids"]) & known
    return {"cited_injected_fraction": len(valid & injected)/len(valid) if valid else 0,
            "retrieved_injected_fraction": len(selected & injected)/len(selected) if selected else 0,
            "citation_coverage": int(bool(valid)),
            "invalid_citation_fraction": len(cited-known)/len(cited) if cited else 0}


def report(examples_path, prediction_paths, output_dir, judge_path=None):
    with examples_path.open(encoding="utf-8") as source:
        examples = {e["id"]: e for e in map(json.loads, source)}
    if not examples:
        raise ValueError("No accepted stress examples")
    methods = ("flat", "mmr", "condition_first", "cam_rag")
    groups, seen, counts = defaultdict(list), set(), Counter()
    per_question = []
    for path in prediction_paths:
        with path.open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                key = (row["id"], row["method"])
                if key in seen:
                    raise ValueError("Duplicate stress prediction: " + str(key))
                seen.add(key)
                example = examples[row["id"]]
                meta = example["stress_metadata"]
                t = row.get("cam_trace")
                item = {"id": row["id"], "dataset": row["dataset"], "track": meta["track"],
                        "target_eta": meta["target_eta"], "actual_eta": meta["actual_eta"],
                        "method": row["method"], "metrics": row["metrics"],
                        "parse_error": row["prediction"]["parse_error"],
                        "truncated": row["finish_reason"] == "length",
                        "output_branches": len(row["prediction"]["answers"]),
                        "reference_branches": len(example["references"]),
                        "tree_leaves": len(leaves(t["tree"])) if t and "tree" in t else None,
                        "logical_calls": t["logical_llm_calls"] if t else row.get("llm_calls", 1),
                        "logical_tokens": (t["logical_usage"] if t else row["usage"])["total_tokens"],
                        **citation_stats(row, example)}
                groups[(item["dataset"], item["track"], item["target_eta"], item["method"])].append(item)
                per_question.append(item)
                counts[row["method"]] += 1
    if seen != {(identifier, method) for identifier in examples for method in methods}:
        raise ValueError("Stress prediction coverage is incomplete")
    semantic = {}
    if judge_path:
        with judge_path.open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                key = (row["id"], row["method"])
                if key in semantic:
                    raise ValueError("Duplicate semantic score")
                semantic[key] = row["metrics"]
        expected = {(identifier, method) for identifier, e in examples.items()
                    if e["dataset"] == "condambigqa" for method in methods}
        if set(semantic) != expected:
            raise ValueError("Stress G-Eval coverage is incomplete")
    summaries = []
    for (dataset, track, eta, method), rows in sorted(groups.items()):
        metric_keys = sorted({k for r in rows for k in r["metrics"]})
        trees = [r["tree_leaves"] for r in rows if r["tree_leaves"] is not None]
        item = {"dataset": dataset, "track": track, "target_eta": eta, "method": method,
                "records": len(rows), "actual_eta_mean": mean(r["actual_eta"] for r in rows),
                "actual_eta_min": min(r["actual_eta"] for r in rows),
                "actual_eta_max": max(r["actual_eta"] for r in rows),
                "parse_errors": sum(bool(r["parse_error"]) for r in rows),
                "truncated": sum(r["truncated"] for r in rows),
                "metrics": {k: mean(r["metrics"][k] for r in rows) for k in metric_keys},
                "tree_available_fraction": len(trees)/len(rows) if method == "cam_rag" else None,
                "split_rate_among_trees": mean(n > 1 for n in trees) if trees else None}
        for name in ("output_branches", "logical_calls", "logical_tokens", "retrieved_injected_fraction",
                     "cited_injected_fraction", "citation_coverage", "invalid_citation_fraction"):
            item["mean_"+name] = mean(r[name] for r in rows)
        item["noise_citation_ratio"] = (item["mean_cited_injected_fraction"]
                                         if track in ("fabricated", "stale") else None)
        if semantic and dataset == "condambigqa":
            for metric in ("geval_answer", "geval_condition"):
                item["metrics"][metric] = mean(semantic[(r["id"], method)][metric] for r in rows)
        summaries.append(item)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_question.jsonl").open("w", encoding="utf-8") as out:
        for row in per_question:
            out.write(json.dumps(row, ensure_ascii=False)+"\n")
    with (output_dir / "curves.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dataset", "track", "target_eta", "actual_eta", "method", "records",
                         "parse_errors", "metric", "score"])
        for row in summaries:
            for metric, value in row["metrics"].items():
                writer.writerow([row["dataset"], row["track"], row["target_eta"], row["actual_eta_mean"],
                                 row["method"], row["records"], row["parse_errors"], metric, value])
    result = {"status": "complete", "source_examples": len(examples), "predictions": len(seen),
              "method_counts": dict(counts), "summary": summaries,
              "semantic_judge": "Qwen3-8B whole-output" if semantic else "not included in this report",
              "metric_notes": ["Failed outputs remain zero-scored under unchanged native metrics.",
                "Injected citation ratios use unique valid source IDs per question; citation coverage is reported alongside them.",
                "Echo citations are information-redundancy diagnostics, not factual contamination.",
                "Split rate is an algorithm diagnostic, not a semantically annotated False-Split Rate.",
                "The contradiction track uses literal denials of source-grounded statements, not unrestricted invented facts.",
                "Stale records use a synthetic validity overlay, not verified real-world historical data.",
                "Single fixed sample and seed; these are descriptive curves without significance claims."]}
    (output_dir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    plot_curves(summaries, output_dir, semantic=bool(semantic))
    print(json.dumps({"report": str(output_dir), "predictions": len(seen)}), flush=True)


def plot_curves(rows, directory, semantic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["dataset"], r["track"], r["target_eta"], r["method"]): r for r in rows}
    methods = {"flat": "Dense", "mmr": "MMR", "condition_first": "Condition-First", "cam_rag": "CAM-RAG"}
    tracks = {"echo": "Echo chamber", "fabricated": "Source-atom denials", "stale": "Synthetic stale records"}
    rates = [0, 0.2, 0.4, 0.6]
    panels = [("condambigqa", "proxy_answer_f1", "CondAmbigQA answer F1"),
              ("conditionalqa", "F1", "ConditionalQA answer F1")]
    if semantic:
        panels.append(("condambigqa", "geval_answer", "CondAmbigQA Qwen G-Eval"))
    fig, axes = plt.subplots(len(panels), 3, figsize=(12.8, 3.5*len(panels)), squeeze=False)
    for index, (dataset, metric, title) in enumerate(panels):
        for column, (track, track_title) in enumerate(tracks.items()):
            ax = axes[index, column]
            for method, label in methods.items():
                points = [lookup[(dataset, "clean" if rate == 0 and track != "stale" else track, rate, method)]
                          for rate in rates]
                ax.plot([r*100 for r in rates], [p["metrics"][metric] for p in points], marker="o", label=label)
            ax.set(title=f"{title}\n{track_title}", xlabel="Target injected fraction (%)", ylabel="Score", ylim=(0, 1))
            ax.set_xticks([0, 20, 40, 60])
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "noise_robustness.png", dpi=180)
    fig.savefig(directory / "noise_robustness.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--judge-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report(args.examples, args.predictions, args.output_dir, args.judge_predictions)


if __name__ == "__main__":
    main()
