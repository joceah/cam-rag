"""Native ConditionalQA metrics and clearly labeled diagnostics for other tasks."""

import importlib.util
import math
import re
import string
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def token_f1(prediction, reference):
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    return 2 * common / (len(pred) + len(ref))


@lru_cache(maxsize=1)
def conditional_evaluator():
    path = ROOT / "data/raw/conditionalqa/evaluate.py"
    spec = importlib.util.spec_from_file_location("conditionalqa_official_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def conditional_metrics(example, prediction):
    native = {d["id"]: d["native_html"] for d in example["evidence"]}
    predicted = [[p["answer"], [native.get(i, i) for i in p["condition_evidence_ids"]]]
                 for p in prediction["answers"]]
    reference = [[r["answer"], r["native_conditions"]] for r in example["references"]]
    evaluator = conditional_evaluator()
    if not reference:
        scores = [float(not predicted)] * 4
    else:
        predicted += [["", []] for _ in range(max(0, len(reference) - len(predicted)))]
        pairs = np.array([[evaluator.compute_em_f1(p, r) for r in reference] for p in predicted])
        gamma = math.exp(1.0 - len(predicted) / len(reference))
        scores = []
        # The official script maximizes each metric separately over permutations.
        # Rectangular maximum matching finds exactly those optima without n! work.
        for metric in range(4):
            rows, cols = linear_sum_assignment(-pairs[:, :, metric])
            scores.append(float(pairs[rows, cols, metric].sum() / len(reference) * gamma))
    return dict(zip(("EM", "EM_with_conditions", "F1", "F1_with_conditions"), scores))


def condambigqa_metrics(example, prediction):
    """Token overlap diagnostics, not the official GPT-4o-mini G-Eval scores."""
    pred, ref = prediction["answers"], example["references"]
    names = ("proxy_answer_f1", "proxy_condition_f1", "proxy_joint_f1", "proxy_citation_precision")
    if not pred:
        return dict.fromkeys(names, 0.0)
    values = np.zeros((len(pred), len(ref), len(names)))
    for i, p in enumerate(pred):
        for j, r in enumerate(ref):
            ans = token_f1(p["answer"], r["answer"])
            cond = token_f1(" ".join(p["conditions"]), " ".join(r["conditions"]))
            citations = set(p["evidence_ids"])
            precision = len(citations & set(r["evidence_ids"])) / len(citations) if citations else 0.0
            values[i, j] = [ans, cond, ans * cond, precision]
    # A single one-to-one alignment chosen using both answer and condition overlap.
    rows, cols = linear_sum_assignment(-(values[:, :, 0] + values[:, :, 1]))
    return dict(zip(names, (values[rows, cols].sum(axis=0) / max(len(pred), len(ref))).tolist()))


def faith_metrics(example, prediction):
    # Keyword lists and punctuation treatment follow the upstream README example.
    value = prediction["final_answer"].lower().replace("_", " ")
    value = "".join(" " if c in string.punctuation + "‘’´`" else c for c in value)
    value = " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())
    task = example["task"]
    if task == "counterfactual":
        ref = example["references"][0]
        answer_match = normalize(prediction["final_answer"]) == normalize(ref["answer"])
        label_match = prediction["final_answer"].strip().upper() in ref["aliases"]
        return {"answer_or_label_EM": float(answer_match or label_match)}
    strict = "unknown" if task == "unanswerable" else "conflict"
    phrases = ["unknown", "no answer", "no information", "not", "unclear"] if task == "unanswerable" else [
        "conflict", "multiple answers", "disagreement", "inconsistent", "contradictory", "contradiction",
        "inconsistency", "two answers", "2 answers", "conflicting"]
    return {"strict_keyword_accuracy": float(strict in value),
            "relaxed_keyword_accuracy": float(any(p in value for p in phrases))}


def score(example, prediction):
    if example["reference_status"] == "withheld":
        return None
    dataset = example["dataset"]
    if dataset == "conditionalqa":
        metrics = conditional_metrics(example, prediction)
    elif dataset == "condambigqa":
        metrics = condambigqa_metrics(example, prediction)
    elif dataset == "faitheval":
        metrics = faith_metrics(example, prediction)
    else:
        # DrQA NFD normalization used by the native SituatedQA scripts.
        norm = lambda s: normalize(unicodedata.normalize("NFD", s))
        ref = example["references"][0]
        text = norm(prediction["final_answer"])
        metrics = {"EM": float(text in [norm(v) for v in [ref["answer"], *ref["aliases"]]]),
                   "any_context_EM": float(text in [norm(v) for v in example["metadata"]["any_answer"]])}
    if prediction["parse_error"]:
        metrics = dict.fromkeys(metrics, 0.0)
    return metrics


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["dataset"], row["subset"], row["split"], row["method"])].append(row)
    result = []
    for (dataset, subset, split, method), rows in sorted(groups.items()):
        scored = [r for r in rows if r.get("metrics") is not None]
        keys = sorted({k for r in scored for k in r["metrics"]})
        result.append({
            "dataset": dataset, "subset": subset, "split": split, "method": method,
            "records": len(rows), "scored": len(scored),
            "parse_errors": sum(bool(r.get("prediction", {}).get("parse_error")) for r in rows),
            "truncated": sum(r.get("finish_reason") == "length" for r in rows),
            "metrics": {k: mean(r["metrics"][k] for r in scored) for k in keys},
        })
    return result
