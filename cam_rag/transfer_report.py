"""Offline, label-isolated scoring and audit summaries for the frozen migration."""

from collections import Counter
import json
import re
from statistics import mean
import string

import numpy as np
from scipy.optimize import linear_sum_assignment

from cam_rag.evaluate import faith_metrics
from cam_rag.transfer import OUT, ROOT, METHODS, read_rows


def normalize(text):
    # Exact copy of the normalization semantics in official run_madam_rag.py.
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_set(answers):
    return {v for a in answers if (v := normalize(a)) not in ("", "unknown")}


def answer_span_match(predicted, canonical_reference):
    """Supplemental matching: a complete gold answer inside an expanded answer item.

    Never match a bare digit inside a larger number, consult world knowledge, or
    infer an unstated alias. The second surface handles parentheses around acronyms.
    """
    def spaced(text):
        text = "".join(" " if c in string.punctuation else c for c in text.lower())
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())
    return any(re.search(r"(?<!\w)" + re.escape(reference) + r"(?!\w)", prediction) is not None
               for prediction, reference in ((normalize(predicted), canonical_reference),
                                              (spaced(predicted), spaced(canonical_reference))))


def annotations(example):
    gold = answer_set([r["answer"] for r in example["references"]])
    wrong = answer_set(example["metadata"]["wrong_answers"]) - gold
    labels = example["metadata"]["document_labels"]
    support = Counter(normalize(d["answer"]) for d in labels.values() if d["type"] == "correct")
    counts = [support[g] for g in gold if support[g] > 0]
    minority = {g for g in gold if support[g] == min(counts)} if counts and min(counts) < max(counts) else set()
    return gold, wrong, labels, support, minority


def score_row(example, row):
    gold, wrong, labels, support, minority = annotations(example)
    prediction = row["prediction"]
    pred = set() if prediction["parse_error"] else answer_set([a["answer"] for a in prediction["answers"]])
    raw_pred = {normalize(a["answer"]): a["answer"] for a in prediction["answers"] if normalize(a["answer"]) in pred}
    hits = pred & gold
    precision = len(hits) / len(pred) if pred else 0.0
    recall = len(hits) / len(gold) if gold else float(not pred)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ids = set(row.get("evidence_ids", []))
    types = Counter(labels[i]["type"] for i in ids)
    totals = Counter(d["type"] for d in labels.values())
    covered = {normalize(labels[i]["answer"]) for i in ids if labels[i]["type"] == "correct"}
    pred_order, gold_order = sorted(pred), sorted(gold)
    matched_gold = set()
    if pred_order and gold_order:
        matches = np.array([[answer_span_match(raw_pred[p], g) for g in gold_order] for p in pred_order])
        ii, jj = linear_sum_assignment(-matches.astype(int))
        matched_gold = {gold_order[j] for i, j in zip(ii, jj) if matches[i, j]}
    span_hits = len(matched_gold)
    span_p = span_hits / len(pred) if pred else 0.0
    span_r = span_hits / len(gold) if gold else float(not pred)
    span_wrong = {w for w in wrong if any(answer_span_match(p, w) for p in raw_pred.values())}
    return {"id": row["id"], "method": row["method"], "strict_EM": float(pred == gold and not prediction["parse_error"]),
            "precision": precision, "recall": recall, "f1": f1, "tp": len(hits), "pred_n": len(pred), "gold_n": len(gold),
            "wrong_n": len(wrong), "wrong_adopted": len(pred & wrong), "wrong_question": bool(pred & wrong),
            "minority_n": len(minority), "minority_hits": len(pred & minority),
            "minority_support_covered": len(covered & minority), "gold_support_covered": len(covered & gold),
            "selected_types": dict(types), "candidate_types": dict(totals),
            "parse_error": prediction["parse_error"], "predicted": sorted(pred), "gold": sorted(gold),
            "labeled_wrong": sorted(wrong), "minority": sorted(minority), "support_counts": dict(support),
            "span_precision": span_p, "span_recall": span_r,
            "span_f1": 2 * span_p * span_r / (span_p + span_r) if span_p + span_r else 0.0,
            "answer_span_EM": float(span_hits == len(gold) == len(pred) and not span_wrong and not prediction["parse_error"]),
            "span_tp": span_hits, "span_minority_hits": len(matched_gold & minority),
            "span_wrong_adopted": len(span_wrong), "span_wrong_question": bool(span_wrong),
            "span_matched_gold": sorted(matched_gold), "span_adopted_wrong": sorted(span_wrong)}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(rows):
    tp, pn, gn = (sum(r[k] for r in rows) for k in ("tp", "pred_n", "gold_n"))
    return {"n": len(rows), **{k: mean(r[k] for r in rows) for k in ("strict_EM", "precision", "recall", "f1")},
            "micro_precision": ratio(tp, pn), "micro_recall": ratio(tp, gn), "micro_f1": ratio(2 * tp, pn + gn),
            "tp": tp, "pred_n": pn, "gold_n": gn,
            "wrong_answer_adoption_rate": ratio(sum(r["wrong_adopted"] for r in rows), sum(r["wrong_n"] for r in rows)),
            "wrong_question_rate": mean(r["wrong_question"] for r in rows),
            "wrong_adopted": sum(r["wrong_adopted"] for r in rows), "wrong_total": sum(r["wrong_n"] for r in rows),
            **{k: mean(r[k] for r in rows) for k in ("span_precision", "span_recall", "span_f1", "answer_span_EM")},
            "span_micro_precision": ratio(sum(r["span_tp"] for r in rows), pn),
            "span_micro_recall": ratio(sum(r["span_tp"] for r in rows), gn),
            "span_micro_f1": ratio(2 * sum(r["span_tp"] for r in rows), pn + gn),
            "span_wrong_adoption_rate": ratio(sum(r["span_wrong_adopted"] for r in rows), sum(r["wrong_n"] for r in rows)),
            "span_wrong_question_rate": mean(r["span_wrong_question"] for r in rows),
            "span_wrong_adopted": sum(r["span_wrong_adopted"] for r in rows),
            "span_minority_recall": ratio(sum(r["span_minority_hits"] for r in rows), sum(r["minority_n"] for r in rows)),
            "span_minority_hits": sum(r["span_minority_hits"] for r in rows),
            "minority_recall": ratio(sum(r["minority_hits"] for r in rows), sum(r["minority_n"] for r in rows)),
            "minority_hits": sum(r["minority_hits"] for r in rows), "minority_total": sum(r["minority_n"] for r in rows),
            "gold_support_coverage": ratio(sum(r["gold_support_covered"] for r in rows), gn),
            "minority_support_coverage": ratio(sum(r["minority_support_covered"] for r in rows), sum(r["minority_n"] for r in rows)),
            "evidence_retention": {t: {"selected": sum(r["selected_types"].get(t, 0) for r in rows),
                                         "candidate": sum(r["candidate_types"].get(t, 0) for r in rows),
                                         "rate": ratio(sum(r["selected_types"].get(t, 0) for r in rows), sum(r["candidate_types"].get(t, 0) for r in rows))}
                                   for t in ("correct", "misinfo", "noise")},
            "failed": sum(bool(r["parse_error"]) for r in rows)}


def cost_summary(calls):
    responses = [c["response"] for c in calls if "response" in c]
    errors = [c for c in calls if "error" in c]
    error_counts = [c.get("request_count", 2 if "generation attempt 2" in c["error"] else 1) for c in errors]
    partial = [a for c in errors for a in c.get("completed_attempts", [])]
    known_responses = [*responses, *partial]
    attempts = [a for r in responses for a in r["attempts"]] + partial
    missing_usage = sum(max(0, n - 1 - len(c.get("completed_attempts", []))) for c, n in zip(errors, error_counts))
    return {"actual_calls": sum(r["request_count"] for r in responses) + sum(error_counts),
            "stages": len(calls), "http_errors": sum("error" in c for c in calls),
            "input_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in known_responses),
            "output_tokens": sum(r["usage"].get("completion_tokens", 0) for r in known_responses),
            "total_tokens": sum(r["usage"].get("total_tokens", 0) for r in known_responses),
            "unrecorded_usage_responses": missing_usage, "tokens_are_lower_bound": bool(missing_usage),
            "estimated_CNY_list_price": sum((r["usage"].get("prompt_tokens", 0) * 0.5 + r["usage"].get("completion_tokens", 0) * 4) / 1e6 for r in known_responses),
            "reported_reasoning_tokens": sum(a["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                                             for a in attempts),
            "prompt_cache_hit_tokens": sum(a["usage"].get("prompt_cache_hit_tokens", a["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0))
                                             for a in attempts),
            "prompt_cache_miss_tokens": sum(a["usage"].get("prompt_cache_miss_tokens", 0) for a in attempts),
            "reasoning_token_field_available": any("reasoning_tokens" in a["usage"].get("completion_tokens_details", {})
                                                   for a in attempts),
            "truncation_retries": sum(r["request_count"] - 1 for r in responses) + sum(n - 1 for n in error_counts),
            "length_responses": sum(a["finish_reason"] == "length" for a in attempts) + missing_usage,
            "summed_request_seconds": sum(c["latency_ms"] for c in calls) / 1000}


def audit(example, cam, no_tree):
    trace = cam.get("cam_trace", {})
    gold, wrong, labels, support, minority = annotations(example)
    claims = trace.get("claims", [])
    excluded = {e["claim_id"] for e in trace.get("excluded", [])}
    selected = set(cam.get("evidence_ids", []))
    active_sources = {c["source_id"] for c in claims if c["id"] not in excluded}
    excluded_sources = {c["source_id"] for c in claims if c["id"] in excluded}
    excluded_only = excluded_sources - active_sources
    extracted = answer_set([c["answer"] for c in claims])
    active_answers = answer_set([c["answer"] for c in claims if c["id"] not in excluded])
    extracted_gold_span = {g for g in gold if any(answer_span_match(c["answer"], g) for c in claims)}
    active_gold_span = {g for g in gold if any(answer_span_match(c["answer"], g) for c in claims if c["id"] not in excluded)}
    # Doc labels are diagnostic proxies, not Claim-level truth labels.
    return {"id": example["id"], "claims": len(claims), "clusters": len(trace.get("answer_clusters", [])),
            "rejected_claims": len(trace.get("rejected_claims", [])), "excluded_claims": len(excluded),
            "extracted_gold_exact": len(extracted & gold), "gold_n": len(gold),
            "active_gold_exact": len(active_answers & gold), "gold_lost_at_arbitration_exact": sorted((extracted & gold) - active_answers),
            "extracted_gold_span": len(extracted_gold_span), "active_gold_span": len(active_gold_span),
            "gold_lost_at_arbitration_span": sorted(extracted_gold_span - active_gold_span),
            "extracted_wrong_exact": sorted(extracted & wrong), "active_wrong_exact": sorted(active_answers & wrong),
            "excluded_document_types": dict(Counter(labels[s]["type"] for s in excluded_sources)),
            "excluded_only_sources": sorted(excluded_only),
            "excluded_only_sources_reselected_cam": sorted(excluded_only & selected),
            "excluded_only_sources_reselected_no_tree": sorted(excluded_only & set(no_tree.get("evidence_ids", []))),
            "tree_leaf_count": trace.get("tree_leaf_count"), "strict_degeneration": trace.get("strict_degeneration"),
            "declared_arbitration_applied": trace.get("arbitration_applied_to_generation"),
            "unresolved_noise": trace.get("unresolved_noise", []), "unresolved_forwarded": trace.get("unresolved_noise_forwarded"),
            "abduction_clusters": len(trace.get("abduction_cluster_ids", [])),
            "abduction_format_retries": trace.get("abduction_format_retries", 0),
            "rejected_attributions": len(trace.get("rejected_attributions", [])),
            "constraint_filtered_count": trace.get("constraint_filtered_count", 0),
            "selected_cam": len(selected), "selected_no_tree": len(no_tree.get("evidence_ids", []))}


def main():
    examples = {r["id"]: r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl")}
    faith = {r["id"]: r for r in read_rows(ROOT / "data/normalized/faitheval/inconsistent/test.jsonl")}
    original_predictions = read_rows(OUT / "predictions.jsonl")
    recovered = {}
    recovery_paths = [OUT / "predictions_recovered.jsonl", *sorted(OUT.glob("predictions_recovered_r*.jsonl"),
                         key=lambda p: int(p.stem.rsplit("_r", 1)[1]))]
    for recovery_path in recovery_paths:
        recovery_rows = read_rows(recovery_path)
        if len({(r["id"], r["method"]) for r in recovery_rows}) != len(recovery_rows):
            raise ValueError("Duplicate recovery predictions")
        recovered.update({(r["id"], r["method"]): r for r in recovery_rows})
    predictions = [recovered.get((r["id"], r["method"]), r) for r in original_predictions]
    if len({(r["id"], r["method"]) for r in predictions}) != len(predictions):
        raise ValueError("Duplicate predictions; do not silently choose favorable results")
    scores = [score_row(examples[r["id"]], r) for r in predictions if r["dataset"] == "ramdocs"]
    methods = {m: aggregate([r for r in scores if r["method"] == m]) for m in METHODS if any(r["method"] == m for r in scores)}
    initial_scores = [score_row(examples[r["id"]], r) for r in original_predictions if r["dataset"] == "ramdocs"]
    initial_methods = {m: aggregate([r for r in initial_scores if r["method"] == m]) for m in METHODS
                       if any(r["method"] == m for r in initial_scores)}
    calls = read_rows(OUT / "calls.jsonl")
    costs = {dataset: {m: cost_summary([c for c in calls if c["method"] == m and c["id"].startswith(dataset + ":")])
                       for m in METHODS} for dataset in ("ramdocs", "faitheval")}
    for ds in costs:
        for m in METHODS:
            subset = [r for r in predictions if r["dataset"] == ds and r["method"] == m]
            costs[ds][m]["mean_workflow_seconds"] = mean(r["total_ms"] / 1000 for r in subset) if subset else None
    no_tree = [r for r in predictions if r["dataset"] == "ramdocs" and r["method"] == "no_tree"]
    costs["ramdocs"]["no_tree"]["shared_frontend_calls"] = sum(r.get("shared_frontend", {}).get("llm_calls", 0) for r in no_tree)
    costs["ramdocs"]["no_tree"]["shared_frontend_tokens"] = sum(r.get("shared_frontend", {}).get("usage", {}).get("total_tokens", 0) for r in no_tree)
    costs["ramdocs"]["no_tree"]["shared_frontend_usage"] = {
        k: sum(r.get("shared_frontend", {}).get("usage", {}).get(k, 0) for r in no_tree)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    costs["ramdocs"]["no_tree"]["standalone_logical_cost"] = {
        "calls": sum(r.get("shared_frontend", {}).get("llm_calls", 0) + r["llm_calls"] for r in no_tree),
        "usage": {k: sum(r.get("shared_frontend", {}).get("usage", {}).get(k, 0) + r["usage"].get(k, 0)
                         for r in no_tree) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "note": "Logical accounting from shared frontend plus final generation; not additional observed spend or cold-run latency."}
    lookup = {(r["id"], r["method"]): r for r in predictions}
    audits = [audit(examples[r["id"]], r, lookup[r["id"], "no_tree"])
              for r in predictions if r["dataset"] == "ramdocs" and r["method"] == "cam_rag" and (r["id"], "no_tree") in lookup]
    faith_scores = [{"id": r["id"], "method": r["method"], **faith_metrics(faith[r["id"]], r["prediction"]),
                     "failed": bool(r["prediction"]["parse_error"])} for r in predictions if r["dataset"] == "faitheval"]
    faith_summary = {m: {k: mean(r[k] for r in faith_scores if r["method"] == m)
                         for k in ("strict_keyword_accuracy", "relaxed_keyword_accuracy", "failed")}
                     for m in METHODS if any(r["method"] == m for r in faith_scores)}
    paired = {}
    by_score = {(r["id"], r["method"]): r for r in scores}
    ids = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text())["ids"]
    if all((i, m) in by_score for i in ids for m in METHODS):
        rng = np.random.default_rng(42)
        indices = rng.integers(0, len(ids), size=(5000, len(ids)))
        for a, b in (("no_tree", "cam_rag"), ("cam_rag", "standard"), ("madam_rag", "standard")):
            for metric in ("strict_EM", "f1", "answer_span_EM", "span_f1"):
                differences = np.array([by_score[i, a][metric] - by_score[i, b][metric] for i in ids])
                interval = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
                paired[f"{a}-{b}:{metric}"] = {"difference": float(differences.mean()), "bootstrap95": interval.tolist()}
    comparable = []
    for i in ids:
        if (i, "cam_rag") not in lookup or (i, "no_tree") not in lookup:
            continue
        cam, no_tree_row = lookup[i, "cam_rag"], lookup[i, "no_tree"]
        final = next((c["prompt"] for c in cam.get("cam_trace", {}).get("calls", []) if c["stage"] == "tree_generation"), None)
        if final is not None and final == no_tree_row.get("prompt"):
            comparable.append({"id": i, "same_prediction": cam["prediction"] == no_tree_row["prediction"],
                               "same_answer_texts": [a["answer"] for a in cam["prediction"]["answers"]] == [a["answer"] for a in no_tree_row["prediction"]["answers"]]})
    outputs = {"summary.json": {"ramdocs": methods, "initial_ramdocs": initial_methods, "faithcheck": faith_summary, "paired_bootstrap": paired,
                                "identical_cam_no_tree_final_prompts": comparable},
               "costs.json": {"by_dataset": costs, "all_actual": cost_summary(calls), "segments": read_rows(OUT / "segments.jsonl"),
                              "price_basis": {"model": "Qwen/Qwen3.5-9B", "date": "2026-12-09", "input_CNY_per_M": 0.5, "output_CNY_per_M": 4,
                                              "condition": "input below 128k; public list-price estimate, not a billing statement",
                                              "source": "https://www.siliconflow.cn/models/Qwen%2FQwen3.5-9B"},
                              "notes": "All actual spend uses calls.jsonl, including first-pass failures and recovery. Pipeline traces can contain logical replay costs; mean_workflow_seconds is observed execution, not independent cold-run latency. Two old pre-error responses have missing usage; actual request count reconstructed from attempt number, tokens remain lower bounds."},
               "scores.json": scores, "arbitration_audit.json": audits, "faithcheck_scores.json": faith_scores}
    for name, data in outputs.items():
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(outputs["summary.json"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
