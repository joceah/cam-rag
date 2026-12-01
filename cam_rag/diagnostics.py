"""Compare saved CondAmbigQA answers without making model requests."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from cam_rag.evaluate import normalize, token_f1


def harmonic(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def answer_pr(actual, expected):
    actual, expected = normalize(actual).split(), normalize(expected).split()
    if not actual or not expected:
        value = float(actual == expected)
        return value, value
    overlap = sum((Counter(actual) & Counter(expected)).values())
    return overlap / len(actual), overlap / len(expected)


def inspect_row(row, example):
    predicted, references = row["prediction"]["answers"], example["references"]
    precision, recall = np.zeros(len(references)), np.zeros(len(references))
    matched = []
    if predicted and not row["prediction"]["parse_error"]:
        values = np.array([[token_f1(p["answer"], r["answer"]) + token_f1(
            " ".join(p["conditions"]), " ".join(r["conditions"])) for r in references] for p in predicted])
        rows, cols = linear_sum_assignment(-values)
        for i, j in zip(rows, cols):
            precision[j], recall[j] = answer_pr(predicted[i]["answer"], references[j]["answer"])
            matched.append({"prediction_index": int(i), "reference_index": int(j),
                            "precision": precision[j], "recall": recall[j]})
    factor = len(references) / max(len(predicted), len(references))
    f1 = factor * mean(harmonic(p, r) for p, r in zip(precision, recall))
    assert abs(f1 - row["metrics"]["proxy_answer_f1"]) < 1e-10
    return {"branches": len(predicted), "answer_words": sum(len(p["answer"].split()) for p in predicted),
            "reference_branches": len(references), "extra_branches": max(0, len(predicted) - len(references)),
            "missing_branches": max(0, len(references) - len(predicted)), "branch_factor": factor,
            "precision_by_reference": precision.tolist(), "recall_by_reference": recall.tolist(),
            "macro_precision": factor * float(precision.mean()), "macro_recall": factor * float(recall.mean()),
            "answer_f1": f1, "matched": matched}


def decomposition(before, after):
    bp, br = before["precision_by_reference"], before["recall_by_reference"]
    ap, ar = after["precision_by_reference"], after["recall_by_reference"]
    old_content = mean(harmonic(p, r) for p, r in zip(bp, br))
    new_content = mean(harmonic(p, r) for p, r in zip(ap, ar))
    scale = (before["branch_factor"] + after["branch_factor"]) / 2
    p_effect = scale * mean((harmonic(p, s) - harmonic(q, s) + harmonic(p, r) - harmonic(q, r)) / 2
                            for p, q, r, s in zip(ap, bp, ar, br))
    r_effect = scale * mean((harmonic(q, r) - harmonic(q, s) + harmonic(p, r) - harmonic(p, s)) / 2
                            for p, q, r, s in zip(ap, bp, ar, br))
    branch_effect = (old_content + new_content) / 2 * (after["branch_factor"] - before["branch_factor"])
    delta = after["answer_f1"] - before["answer_f1"]
    assert abs(p_effect + r_effect + branch_effect - delta) < 1e-10
    return {"precision_effect": p_effect, "recall_effect": r_effect,
            "extra_branch_penalty_effect": branch_effect, "answer_f1_delta": delta}


def summarize(rows):
    pairs = [p for r in rows for p in r["matched"]]
    return {"questions": len(rows),
            "mean_words_per_answer_branch": sum(r["answer_words"] for r in rows) / sum(r["branches"] for r in rows),
            "mean_answer_words_per_question": mean(r["answer_words"] for r in rows),
            "mean_branches_per_question": mean(r["branches"] for r in rows),
            "macro_precision": mean(r["macro_precision"] for r in rows),
            "macro_recall": mean(r["macro_recall"] for r in rows),
            "matched_pair_precision": mean(p["precision"] for p in pairs),
            "matched_pair_recall": mean(p["recall"] for p in pairs),
            "answer_f1": mean(r["answer_f1"] for r in rows),
            "extra_branches": sum(r["extra_branches"] for r in rows),
            "missing_branches": sum(r["missing_branches"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selected = json.loads(args.ids_file.read_text(encoding="utf-8"))["ids"]
    ids = set(selected)
    def load(path, method=None):
        with path.open(encoding="utf-8") as source:
            return {r["id"]: r for r in map(json.loads, source) if r["id"] in ids and
                    (method is None or r["method"] == method)}
    examples, baseline, cam = load(args.examples), load(args.baseline, "condition_first"), load(args.predictions, "cam_rag")
    assert set(examples) == set(baseline) == set(cam) == ids
    pairs = []
    for rid in selected:
        before, after = inspect_row(baseline[rid], examples[rid]), inspect_row(cam[rid], examples[rid])
        pairs.append({"id": rid, "condition_first": before, "cam_rag": after,
                      "decomposition": decomposition(before, after)})
    result = {"scope": "saved fixed development set; zero model calls", "ids_file": str(args.ids_file),
              "baseline": str(args.baseline), "predictions": str(args.predictions),
              "word_count": "whitespace words; per-branch mean is pooled over all predicted answer branches",
              "alignment": "unchanged maximum-weight answer-F1 + condition-F1 assignment",
              "decomposition_note": "Exact algebraic two-factor decomposition, then precision/recall Shapley decomposition; not causal attribution. Missing references have zero precision and recall.",
              "condition_first": summarize([p["condition_first"] for p in pairs]),
              "cam_rag": summarize([p["cam_rag"] for p in pairs]),
              "decomposition": {k: mean(p["decomposition"][k] for p in pairs) for k in pairs[0]["decomposition"]},
              "per_question": pairs}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "per_question.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "cf_words", "cam_words", "cf_branches", "cam_branches", *result["decomposition"]])
        for p in pairs:
            writer.writerow([p["id"], p["condition_first"]["answer_words"], p["cam_rag"]["answer_words"],
                             p["condition_first"]["branches"], p["cam_rag"]["branches"], *p["decomposition"].values()])
    print(json.dumps({k: v for k, v in result.items() if k != "per_question"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
