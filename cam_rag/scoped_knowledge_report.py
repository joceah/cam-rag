"""Scoring and audit report for the reviewed Scoped-Knowledge experiment."""

from collections import Counter
import hashlib
import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from cam_rag.transfer import ROOT, read_rows
from cam_rag.method.output_protocol import decode_object
from cam_rag.transfer_report import aggregate, annotations, answer_span_match, normalize, score_row

OUT = ROOT / "results/dr_rag_scoped_knowledge_20261210"
OLD = ROOT / "results/dr_rag_discovery_challenge_20261210"
DOC = ROOT / "docs/core_results/dr_rag_scoped_knowledge_20261210.md"
IDS = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))["ids"]
METHODS = ("d0", "d1", "d2")


def _last(rows):
    out = {}
    for r in rows:
        out[r["id"], r["method"]] = r
    return out


def _bundles():
    inputs = {r["id"]: r for r in read_rows(OLD / "discovery_inputs.jsonl")}
    d = {r["id"]: r for r in read_rows(OLD / "discovery.jsonl")}
    return {i: {"id": i, "query": inputs[i]["query"], "query_context": inputs[i]["query_context"],
                "evidence": inputs[i]["evidence"], "candidates": d[i].get("candidates", [])} for i in IDS}


def _pred_row(bundle, verify, method):
    candidates = bundle["candidates"]
    if verify["status"] in ("no_approved_scope", "probe_failed_preserved"):
        keep = {c["id"] for c in candidates}
    else:
        keep = {i for i, x in verify.get("actions", {}).items() if x.get("action") == "keep"}
    answers = [{"answer": c["answer"], "citations": c.get("citations", [])} for c in candidates if c["id"] in keep]
    return {"id": bundle["id"], "dataset": "ramdocs", "method": method,
            "prediction": {"answers": answers, "final_answer": "; ".join(a["answer"] for a in answers), "parse_error": None},
            "engineering_status": verify["status"], "evidence_ids": [d["id"] for d in bundle["evidence"]],
            "keep_ids": sorted(keep), "actions": verify.get("actions", {}), "reason": verify.get("reason")}


def _boundary(candidates, gold):
    pred = [(c["id"], c["answer"]) for c in candidates]
    gs = sorted(gold)
    if not pred or not gs:
        return []
    m = np.array([[answer_span_match(a, g) for _, a in pred] for g in gs], dtype=int)
    ii, jj = linear_sum_assignment(-m)
    return [(pred[j][0], gs[i]) for i, j in zip(ii, jj) if m[i, j]]


def _mechanism(ex, bundle, pred, verify):
    gold, wrong, *_ = annotations(ex)
    g = {normalize(x) for x in gold}; w = {normalize(x) for x in wrong}
    cats = {}
    for c in bundle["candidates"]:
        k = normalize(c["answer"])
        cats[c["id"]] = "cross" if k in g and k in w else "correct" if k in g else "labeled_wrong" if k in w else "unlabeled"
    initial_correct = {i for i, c in cats.items() if c in ("correct", "cross")}
    initial_wrong = {i for i, c in cats.items() if c == "labeled_wrong"}
    deleted = {i for i, x in verify.get("actions", {}).items() if x.get("action") == "delete"}
    kept = set(pred["keep_ids"])
    bp = dict(_boundary(bundle["candidates"], gold))
    bw = dict(_boundary(bundle["candidates"], wrong))
    selected = [c for c in bundle["candidates"] if c["id"] in kept]
    bs = dict(_boundary(selected, gold))
    return {"id": bundle["id"], "method": pred["method"], "status": verify["status"],
            "candidates": bundle["candidates"], "categories": cats, "keep_ids": sorted(kept),
            "deleted_ids": sorted(deleted), "initial_correct_ids": sorted(initial_correct),
            "initial_wrong_ids": sorted(initial_wrong), "initial_unlabeled_ids": sorted(set(cats) - initial_correct - initial_wrong),
            "deleted_correct_ids": sorted(deleted & initial_correct), "deleted_wrong_ids": sorted(deleted & initial_wrong),
            "discovery_omissions_strict": sorted(g - {normalize(c["answer"]) for c in bundle["candidates"]}),
            "boundary_initial": bp, "boundary_selected": bs,
            "boundary_wrong_initial": bw,
            "challenge_losses_boundary": sorted(set(bp.values()) - set(bs.values())),
            "actions": verify.get("actions", {}), "engineering_reason": verify.get("reason")}


def _bootstrap(a, b, ids, key):
    if not ids:
        return {"difference": None, "bootstrap95": [None, None], "n": 0}
    vals = np.array([a[i][key] - b[i][key] for i in ids], dtype=float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(ids), size=(10000, len(ids)))
    return {"difference": float(vals.mean()), "bootstrap95": np.quantile(vals[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            "n": len(ids), "seed": 42, "bootstrap_n": 10000}


def _stage_cost():
    calls = read_rows(OUT / "calls.jsonl")
    stage_lookup = {}
    for row in read_rows(OUT / "stage_calls.jsonl"):
        response = row.get("response", {})
        stage_lookup[row.get("id"), row.get("method"), row.get("prompt"), response.get("text")] = row.get("stage")
    for row in calls:
        row["stage"] = stage_lookup.get((row.get("id"), row.get("method"), row.get("prompt"), row.get("response", {}).get("text")),
                                         row.get("method", "unknown"))
    def one(rows):
        responses = [r["response"] for r in rows if "response" in r]
        errors = [r for r in rows if "error" in r]
        usages = [r.get("usage", {}) for r in responses]
        usages.extend(a.get("usage", {}) for r in errors for a in r.get("completed_attempts", []) if a.get("usage"))
        success_http = sum(r.get("response", {}).get("request_count", 1) for r in rows if "response" in r)
        failed_http = sum(r.get("request_count", 1) for r in errors)
        return {"stage_records": len(rows), "actual_http_requests": success_http + failed_http,
                "format_retry_records": sum(":format_retry" in r.get("stage", "") for r in rows),
                "successful_length_retries": sum(max(0, r.get("response", {}).get("request_count", 1) - 1) for r in rows if "response" in r),
                "length_retries": sum(max(0, r.get("response", {}).get("request_count", 1) - 1) for r in rows if "response" in r),
                "failed_attempts": failed_http,
                "http_errors": len(errors),
                "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in usages),
                "completion_tokens": sum(r.get("completion_tokens", 0) for r in usages),
                "total_tokens": sum(r.get("total_tokens", 0) for r in usages)}
    all_rows = one(calls)
    by_stage = {s: one([r for r in calls if r.get("stage", "").startswith(s)])
                for s in ("scope", "d0_verify", "d1_probe", "d2_probe", "d1_verify", "d2_verify")}
    return {"all_attempts": all_rows, "by_stage": by_stage}


def _scope_audit(bundles, scopes, decisions):
    approved = {(r["qid"], r["pid"]) for r in decisions if r["decision"] == "approve"}
    audits, literal = [], 0
    for i in IDS:
        row = scopes[i]
        for a in row.get("audits", []):
            literal += len(a.get("literal_leaks", []))
        audits.append({"id": i, "status": row.get("status"), "engineering_status": row.get("engineering_status"),
                       "groups": [{"pid": g["id"], "question": g["question"], "candidate_ids": g["candidate_ids"],
                                   "scope_anchors": g["scope_anchors"], "approved": (i, g["id"]) in approved}
                                  for g in row.get("groups", [])],
                       "unprobeable": row.get("unprobeable", []),
                       "literal_leak_count": sum(len(a.get("literal_leaks", [])) for a in row.get("audits", [])),
                       "semantic_review_required": bool(row.get("audits"))})
    return audits, literal


def _old_contradictions(paths):
    rules = [(re.compile(r"no (?:factual )?contradiction|no scope mismatch|candidate accurately|should be kept|is supported|is correct", re.I), "delete_reason_affirms_keep"),
             (re.compile(r"factually incorrect|unsupported|factual contradiction|should be (?:deleted|removed)|is wrong|error", re.I), "keep_reason_affirms_delete")]
    rows = []
    for path in paths:
        if not path.exists():
            continue
        rows.extend(read_rows(path))
    out = []
    for row in rows:
        candidates = {c["id"]: c.get("answer") for c in row.get("input_payload", {}).get("candidates", [])}
        for raw in row.get("raw_responses", []):
            try:
                data = decode_object(raw)
            except Exception:
                continue
            for d in data.get("deletions", []):
                for pattern, rule in rules[:1]:
                    if pattern.search(d.get("reason", "")):
                        out.append({"id": row.get("id"), "method": row.get("method"), "candidate_id": d.get("id"),
                                    "answer": candidates.get(d.get("id")), "action": "delete", "reason": d.get("reason"), "rule": rule})
            for i in data.get("keep_ids", []):
                reason = ""
                if isinstance(data.get("kept_reasons"), dict):
                    reason = data["kept_reasons"].get(i, "")
                if reason:
                    for pattern, rule in rules[1:]:
                        if pattern.search(reason):
                            out.append({"id": row.get("id"), "method": row.get("method"), "candidate_id": i,
                                        "answer": candidates.get(i), "action": "keep", "reason": reason, "rule": rule})
    unique = {}
    for item in out:
        unique[(item["id"], item["method"], item["candidate_id"], item["action"], item["reason"])] = item
    return list(unique.values())


def _classify_contradictions(items, kind):
    if kind == "new":
        confirmed_keys = {("ramdocs:test:390", "d0_verify", "A2")}
        unclear_keys = {("ramdocs:test:216", "d2_verify", "A1")}
    else:
        confirmed_keys = {("ramdocs:test:49", "c1", "A2"),
                          ("ramdocs:test:13", "c2", "A1"),
                          ("ramdocs:test:16", "c2", "A1"),
                          ("ramdocs:test:52", "c1", "A1"),
                          ("ramdocs:test:101", "c1", "A1"),
                          ("ramdocs:test:216", "c2", "A1"),
                          ("ramdocs:test:301", "c1", "A2"),
                          ("ramdocs:test:301", "c2", "A2"),
                          ("ramdocs:test:456", "c1", "A3")}
        unclear_keys = {("ramdocs:test:47", "c2", "A1"),
                        ("ramdocs:test:332", "c1", "A3"),
                        ("ramdocs:test:377", "c2", "A3")}
    result = {"raw_rule_hits": list(items), "confirmed": [], "unclear": [], "rejected_falsepositive": []}
    for item in items:
        key = item["id"], item["method"], item["candidate_id"]
        if key in confirmed_keys:
            result["confirmed"].append({**item, "manual_reason": "reason explicitly affirms the opposite action without only a scope/conditional caveat"})
        elif key in unclear_keys:
            result["unclear"].append({**item, "manual_reason": "reason raises a possible scope issue but also acknowledges support; not a clear action contradiction"})
        else:
            result["rejected_falsepositive"].append({**item, "manual_reason": "surface keyword hit is explained by evidence qualification, another fragment, or an explicit keep/uncertainty instruction"})
    return result


def _new_contradictions(verifies, bundles):
    rules = [(re.compile(r"no (?:factual )?contradiction|no scope mismatch|candidate accurately|should be kept|is supported|is correct", re.I), "delete_reason_affirms_keep"),
             (re.compile(r"factually incorrect|unsupported|factual contradiction|should be (?:deleted|removed)|is wrong|error", re.I), "keep_reason_affirms_delete")]
    out = []
    for row in verifies.values():
        for cid, action in row.get("actions", {}).items():
            reason = action.get("reason", "")
            if action.get("action") == "delete" and rules[0][0].search(reason):
                out.append({"id": row["id"], "method": row["method"], "candidate_id": cid,
                            "answer": next((c["answer"] for c in bundles[row["id"]]["candidates"] if c["id"] == cid), None),
                            "action": "delete", "reason": reason, "rule": rules[0][1]})
            if action.get("action") == "keep" and rules[1][0].search(reason):
                out.append({"id": row["id"], "method": row["method"], "candidate_id": cid,
                            "answer": next((c["answer"] for c in bundles[row["id"]]["candidates"] if c["id"] == cid), None),
                            "action": "keep", "reason": reason, "rule": rules[1][1]})
    return out


def main():
    bundles = _bundles()
    examples = {r["id"]: r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl")}
    scopes = _last(read_rows(OUT / "scope.jsonl"))
    scope_rows = {i: scopes[i, "scope"] for i in IDS}
    decisions = json.loads((OUT / "scope_review_decisions.json").read_text(encoding="utf-8"))
    verifies = _last(read_rows(OUT / "verification.jsonl"))
    rows = {}
    for m, stage in (("d0", "d0_verify"), ("d1", "d1_verify"), ("d2", "d2_verify")):
        rows[m] = [_pred_row(bundles[i], verifies[i, stage], m) for i in IDS]
    scores = {m: {i: score_row(examples[i], r) for i, r in zip(IDS, rows[m])} for m in METHODS}
    summary = {m: aggregate(list(scores[m].values())) for m in METHODS}
    mechs = {m: [_mechanism(examples[i], bundles[i], rows[m][j], verifies[i, ("d0_verify" if m == "d0" else m + "_verify")])
                 for j, i in enumerate(IDS)] for m in METHODS}
    initial_correct = sum(len(x["initial_correct_ids"]) for x in mechs["d0"])
    initial_wrong = sum(len(x["initial_wrong_ids"]) for x in mechs["d0"])
    initial_unlabeled = sum(len(x["initial_unlabeled_ids"]) for x in mechs["d0"])
    mechanism = {}
    for m in METHODS:
        deleted_wrong = sum(len(x["deleted_wrong_ids"]) for x in mechs[m])
        deleted_correct = sum(len(x["deleted_correct_ids"]) for x in mechs[m])
        endpoint_keep = sum(len(set(x["keep_ids"]) & set(x["initial_correct_ids"])) for x in mechs[m])
        initial_boundary = sum(len(x["boundary_initial"]) for x in mechs[m])
        deleted_boundary = sum(len(set(x["boundary_initial"]) - set(x["boundary_selected"])) for x in mechs[m])
        boundary_wrong = sum(len(x["boundary_wrong_initial"]) for x in mechs[m])
        deleted_boundary_wrong = sum(len(set(x["boundary_wrong_initial"]) & set(x["deleted_ids"])) for x in mechs[m])
        deleted_boundary_correct = sum(len(set(x["boundary_initial"]) & set(x["deleted_ids"])) for x in mechs[m])
        mechanism[m] = {"deleted_wrong": deleted_wrong, "deleted_correct": deleted_correct,
                        "correct_keep": endpoint_keep, "initial_correct": initial_correct,
                        "initial_wrong": initial_wrong, "initial_unlabeled": initial_unlabeled,
                        "wrong_deletion_rate": deleted_wrong / initial_wrong if initial_wrong else None,
                        "legal_false_deletion_rate": deleted_correct / initial_correct if initial_correct else None,
                        "correct_keep_rate": endpoint_keep / initial_correct if initial_correct else None,
                        "boundary_initial_correct": initial_boundary, "boundary_loss": deleted_boundary,
                        "boundary_initial_wrong": boundary_wrong,
                        "boundary_deleted_wrong": deleted_boundary_wrong,
                        "boundary_deleted_correct": deleted_boundary_correct,
                        "boundary_wrong_deletion_rate": deleted_boundary_wrong / boundary_wrong if boundary_wrong else None,
                        "boundary_legal_false_deletion_rate": deleted_boundary_correct / initial_boundary if initial_boundary else None}
    d1_success = [i for i in IDS if verifies[i, "d1_verify"]["status"] == "success"]
    d2_success = [i for i in IDS if verifies[i, "d2_verify"]["status"] == "success"]
    paired = {"all50": {k: _bootstrap(scores["d2"], scores["d1"], IDS, k) for k in ("f1", "strict_EM", "span_f1", "answer_span_EM")},
              "both_success": {k: _bootstrap(scores["d2"], scores["d1"], sorted(set(d1_success) & set(d2_success)), k)
                               for k in ("f1", "strict_EM", "span_f1", "answer_span_EM")},
              "approved_scope_subset": {k: _bootstrap(scores["d2"], scores["d1"], sorted(set(d1_success) & set(d2_success)), k)
                                        for k in ("f1", "strict_EM", "span_f1", "answer_span_EM")}}
    scopes_audit, literal = _scope_audit(bundles, scope_rows, decisions)
    probes = _last(read_rows(OUT / "probe.jsonl"))
    probe_values = [v for r in probes.values() for v in r.get("results", {}).values()]
    probe_by_method = {m: [r for (qid, method), r in probes.items() if method == m] for m in ("d1_probe", "d2_probe")}
    approved_rows = [r for r in decisions if r["decision"] == "approve"]
    approved_candidate_pairs = {(r["qid"], cid) for r in approved_rows for cid in r.get("candidate_map", {})}
    approved_candidate_ids = {cid for _, cid in approved_candidate_pairs}
    approved_wrong_ids = {(r["qid"], cid) for r in approved_rows for cid in r.get("candidate_map", {})
                          if cid in set(mechs["d0"][IDS.index(r["qid"])] ["initial_wrong_ids"])}
    approved_correct_ids = {(r["qid"], cid) for r in approved_rows for cid in r.get("candidate_map", {})
                            if cid in set(mechs["d0"][IDS.index(r["qid"])] ["initial_correct_ids"])}
    approved_boundary_wrong_pairs = {(r["qid"], cid) for r in approved_rows for cid in r.get("candidate_map", {})
                                     if cid in set(mechs["d0"][IDS.index(r["qid"])] ["boundary_wrong_initial"])}
    unknown_by_method = {m: {"unknown": sum(str(v).lower() == "unknown" for r in rs for v in r.get("results", {}).values()),
                             "values": sum(len(r.get("results", {})) for r in rs)} for m, rs in probe_by_method.items()}
    approved_scope_literal_leaks = sum(len(a.get("literal_leaks", []))
                                       for qid, row in scope_rows.items()
                                       for a in row.get("audits", [])
                                       if (qid, a.get("raw_group", {}).get("id")) in {(r["qid"], r["pid"]) for r in approved_rows})
    probe_input_checks = []
    for qid in sorted({r["qid"] for r in approved_rows}):
        d1p = probes.get((qid, "d1_probe"), {})
        d2p = probes.get((qid, "d2_probe"), {})
        def probe_payload(row):
            return json.loads(row["prompt"].split("\nINPUT:\n", 1)[1]) if row.get("prompt") else {}
        p1, p2 = probe_payload(d1p), probe_payload(d2p)
        d1_q = p1.get("local_questions", [])
        d2_q = p2.get("local_questions", [])
        d2_valid = set(p2) == {"local_questions"} and all(set(x) == {"pid", "question"} for x in d2_q)
        d1_valid = set(p1) == {"local_questions", "original_evidence"} and all(set(x) == {"pid", "question"} for x in d1_q)
        probe_input_checks.append({"id": qid, "d1_whitelist": d1_valid, "d2_closed_book_whitelist": d2_valid,
                                   "same_local_questions": d1_q == d2_q})
    probe_input_audit = {"d1_valid": sum(x["d1_whitelist"] for x in probe_input_checks),
                         "d2_valid": sum(x["d2_closed_book_whitelist"] for x in probe_input_checks),
                         "same_questions": sum(x["same_local_questions"] for x in probe_input_checks),
                         "total": len(probe_input_checks), "violations": [x for x in probe_input_checks
                                                                            if not (x["d1_whitelist"] and x["d2_closed_book_whitelist"] and x["same_local_questions"])]}
    d2_d1_examples = []
    d2_d1_candidates = []
    for qid in IDS:
        v1, v2 = verifies[qid, "d1_verify"], verifies[qid, "d2_verify"]
        if v1.get("status") != "success" or v2.get("status") != "success" or v1.get("actions") == v2.get("actions"):
            continue
        p1 = probes.get((qid, "d1_probe"), {}).get("results", {})
        p2 = probes.get((qid, "d2_probe"), {}).get("results", {})
        d1_action_map = {cid: x.get("action") for cid, x in v1.get("actions", {}).items()}
        d2_action_map = {cid: x.get("action") for cid, x in v2.get("actions", {}).items()}
        item = {"id": qid, "action_difference": d1_action_map != d2_action_map,
                "d1_probe": p1, "d2_probe": p2,
                "d1_actions": v1.get("actions", {}), "d2_actions": v2.get("actions", {})}
        (d2_d1_candidates if item["action_difference"] else d2_d1_examples).append(item)
    preferred = [x for x in d2_d1_candidates if x["id"] == "ramdocs:test:216"]
    d2_d1_examples = (preferred + [x for x in d2_d1_candidates if x not in preferred] + d2_d1_examples)[:2]
    scope_statuses = Counter(r.get("status") for r in scope_rows.values())
    costs = _stage_cost()
    old_contra_raw = _old_contradictions([OLD / "challenge.jsonl"])
    old_archived_raw = _old_contradictions(sorted(OLD.glob("pre_*challenge*.jsonl")))
    new_contra_raw = _new_contradictions(verifies, bundles)
    old_classified = _classify_contradictions(old_contra_raw, "old")
    new_classified = _classify_contradictions(new_contra_raw, "new")
    OUT.joinpath("old_contradiction_classification.json").write_text(json.dumps(old_classified, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT.joinpath("new_contradiction_classification.json").write_text(json.dumps(new_classified, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT.joinpath("old_archived_contradiction_raw_hits.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in old_archived_raw), encoding="utf-8")
    verification_input_checks = []
    for i in IDS:
        a, b = verifies[i, "d1_verify"], verifies[i, "d2_verify"]
        if a.get("status") == "success" and b.get("status") == "success":
            def payload(row):
                return json.loads(row["prompt"].split("\nINPUT:\n", 1)[1])
            pa, pb = payload(a), payload(b)
            pa.pop("probe_results", None); pb.pop("probe_results", None)
            verification_input_checks.append({"id": i, "same_common_input": pa == pb,
                                              "d1_has_local_questions": "local_questions" in payload(a),
                                              "d2_has_local_questions": "local_questions" in payload(b)})
    verification_checks = {"paired_success": sum(x["same_common_input"] for x in verification_input_checks),
                           "paired_total": len(verification_input_checks),
                           "violations": [x for x in verification_input_checks if not x["same_common_input"]]}
    predictions = [r for m in METHODS for r in rows[m]]
    scores_rows = [dict(scores[m][i], id=i, method=m) for m in METHODS for i in IDS]
    OUT.joinpath("predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions), encoding="utf-8")
    OUT.joinpath("scores.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scores_rows), encoding="utf-8")
    OUT.joinpath("scope_audit.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in scopes_audit), encoding="utf-8")
    OUT.joinpath("mechanism_audit.jsonl").write_text("".join(json.dumps({"id": i, **{m: mechs[m][j] for m in METHODS}}, ensure_ascii=False) + "\n" for j, i in enumerate(IDS)), encoding="utf-8")
    report = {"protocol": "dr-rag-scoped-knowledge-20261210-v2", "summary": summary, "mechanism": mechanism,
              "scope": {"approved_questions": len(set(r["qid"] for r in decisions if r["decision"] == "approve")),
                        "approved_groups": sum(r["decision"] == "approve" for r in decisions), "literal_leaks": literal,
                        "approved_literal_leaks": approved_scope_literal_leaks,
                        "human_rejected_decisions": sum(r["decision"] == "reject" for r in decisions),
                        "human_rejected_groups": sum(r["decision"] == "reject" and r.get("pid") is not None for r in decisions),
                        "semantic_review_required": sum(x["semantic_review_required"] for x in scopes_audit), "audits": scopes_audit},
              "probe": {"records": len(probes), "successful": sum(r.get("status") == "success" for r in probes.values()),
                        "unknown": sum(str(v).lower() == "unknown" for v in probe_values), "values": len(probe_values),
                        "unknown_by_method": unknown_by_method,
                        "approved_candidate_count": len(approved_candidate_pairs), "total_candidate_count": 130,
                        "approved_candidate_ratio": len(approved_candidate_pairs) / 130,
                        "approved_wrong_candidate_count": len(approved_wrong_ids),
                        "approved_correct_candidate_count": len(approved_correct_ids),
                        "approved_boundary_wrong_candidate_count": len(approved_boundary_wrong_pairs)},
              "verification_status": Counter(r["status"] for r in verifies.values()), "paired_d2_minus_d1": paired,
              "costs": costs, "old_contradiction": old_classified, "old_archived_raw_rule_hits": old_archived_raw,
              "new_contradiction": new_classified,
              "verification_checks": verification_checks, "probe_input_audit": probe_input_audit, "d2_d1_examples": d2_d1_examples,
              "scope_statuses": dict(scope_statuses),
              "counts": {"predictions": len(predictions), "scope_audits": len(scopes_audit), "initial_correct": initial_correct,
                         "initial_wrong": initial_wrong, "initial_unlabeled": initial_unlabeled,
                         "scores": len(scores_rows)}}
    OUT.joinpath("summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# DR-RAG Scoped Knowledge 固定 RAMDocs-50 报告", "", "## Scope 人工门控", "",
             "scope 构造后由单人基于原问题、候选、支持引句与完整原文进行答案盲化与范围审查；不使用 gold/评分，不重写或重生成问题。批准 scope 为 17 题、21 groups。未批准题不发 probe，原候选标 no_approved_scope 保留。字符串检查仅是 literal 审计，不能声称语义零泄露。",
             f"literal 泄露命中 {literal}（其中实际发送的批准 local question 命中 {approved_scope_literal_leaks}）；语义审阅项 {sum(x['semantic_review_required'] for x in scopes_audit)}。probe coverage {len(probes)} records / {len(probe_values)} values，D1 unknown {unknown_by_method['d1_probe']['unknown']}/{unknown_by_method['d1_probe']['values']}，D2 unknown {unknown_by_method['d2_probe']['unknown']}/{unknown_by_method['d2_probe']['values']}。批准候选覆盖 {len(approved_candidate_pairs)}/130（严格匹配初始已标错 {len(approved_wrong_ids)}、正确 {len(approved_correct_ids)}；边界匹配已标错 {len(approved_boundary_wrong_pairs)}）；D1/D2 probe input whitelist {probe_input_audit['d1_valid']}/{probe_input_audit['total']}、D2 closed-book {probe_input_audit['d2_valid']}/{probe_input_audit['total']}、问题一致 {probe_input_audit['same_questions']}/{probe_input_audit['total']}；verification D1/D2 common-input 一致 {verification_checks['paired_success']}/{verification_checks['paired_total']}。", "",
             "## 评分", "", "|方法|严格P|严格R|严格F1|严格EM|边界P|边界R|边界F1|边界EM|错误采纳率|少数R|边界错误采纳率|边界少数R|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        a = summary[m]
        lines.append(f"|{m.upper()}|{a['precision']:.4f}|{a['recall']:.4f}|{a['f1']:.4f}|{a['strict_EM']:.4f}|{a['span_precision']:.4f}|{a['span_recall']:.4f}|{a['span_f1']:.4f}|{a['answer_span_EM']:.4f}|{a['wrong_answer_adoption_rate']:.4f}|{a['minority_recall']:.4f}|{a['span_wrong_adoption_rate']:.4f}|{a['span_minority_recall']:.4f}|")
    lines += ["", "## 机制", "", f"初始候选：正确 {initial_correct}、已标错 {initial_wrong}、未标注 {initial_unlabeled}。严格机制按候选 ID 分类；边界机制分别对候选与 gold/wrong 做一对一 span 匹配，评分 P/R/F1/EM 仍沿用 score_row 的评分口径。"]
    for m in METHODS:
        x = mechanism[m]
        lines.append(f"- {m.upper()}：删已标错 {x['deleted_wrong']}（纠正率 {x['wrong_deletion_rate']:.4f}），删合法 {x['deleted_correct']}（合法误删率 {x['legal_false_deletion_rate']:.4f}），实际 keep 正确 {x['correct_keep']}（保留率 {x['correct_keep_rate']:.4f}）；边界初始正确匹配 {x['boundary_initial_correct']}、边界损失 {x['boundary_loss']}；边界已标错 {x['boundary_initial_wrong']}、删除 {x['boundary_deleted_wrong']}（纠正率 {x['boundary_wrong_deletion_rate']:.4f}），边界合法误删 {x['boundary_deleted_correct']}（率 {x['boundary_legal_false_deletion_rate']:.4f}）。")
    lines += ["", "## D2−D1 配对 bootstrap", ""]
    for subset, vals in paired.items():
        f = vals["f1"]; b = vals["span_f1"]
        lines.append(f"- {subset} n={f['n']}：严格 F1 {f['difference']*100:.2f}pp [{f['bootstrap95'][0]*100:.2f}, {f['bootstrap95'][1]*100:.2f}]；边界 F1 {b['difference']*100:.2f}pp [{b['bootstrap95'][0]*100:.2f}, {b['bootstrap95'][1]*100:.2f}]。")
    lines += ["", "## 成本/失败/矛盾审计", "", "成本仅报告 HTTP、格式/长度重试与 tokens，不估计货币；归档 scope smoke 与当前阶段均计入。"]
    for stage, c in costs["by_stage"].items():
        lines.append(f"- {stage}: HTTP {c['actual_http_requests']}，阶段 {c['stage_records']}，格式重试 {c['format_retry_records']}，成功长度重试 {c['successful_length_retries']}，失败尝试 {c['failed_attempts']}，tokens {c['total_tokens']}。")
    lines.append(f"总计 HTTP {costs['all_attempts']['actual_http_requests']}、tokens {costs['all_attempts']['total_tokens']}；scope 状态 {dict(scope_statuses)}（程序 scope mapping/anchor 服务失败 {scope_statuses.get('failed', 0)}，程序 rejected_scope {scope_statuses.get('rejected_scope', 0)}；人工 review reject decisions {report['scope']['human_rejected_decisions']}，其中带 group ID {report['scope']['human_rejected_groups']}）。各阶段最终 HTTP 错误：" + ", ".join(f"{s}={c['http_errors']}" for s, c in costs['by_stage'].items()) + f"。验证状态：no_approved_scope {sum(r.get('status') == 'no_approved_scope' for r in verifies.values())}，probe_failed_preserved {sum(r.get('status') == 'probe_failed_preserved' for r in verifies.values())}；未把依赖失败当语义收益。")
    lines.append(f"严格匹配的批准 scope 未覆盖初始已标错候选（{len(approved_wrong_ids)} 个），但边界匹配仍覆盖 {len(approved_boundary_wrong_pairs)} 个已标错候选；因此 D1/D2 严格纠正率为 0 只能说明门控覆盖结构，不能绝对声称没有错误候选参与探测。no-scope 候选按原候选保留并单列工程状态。")
    lines.append(f"旧正式 C1/C2：raw rule hits {len(old_classified['raw_rule_hits'])}，人工确认 {len(old_classified['confirmed'])} 响应（{len({(x['id'], x['method'], x['candidate_id']) for x in old_classified['confirmed']})} pair），不确定 {len(old_classified['unclear'])} 响应（{len({(x['id'], x['method'], x['candidate_id']) for x in old_classified['unclear']})} pair），误报/排除 {len(old_classified['rejected_falsepositive'])} 响应（{len({(x['id'], x['method'], x['candidate_id']) for x in old_classified['rejected_falsepositive']})} pair）；旧归档 prompt 仅另列 raw hits {len(old_archived_raw)}。新 D0/D1/D2：raw hits {len(new_classified['raw_rule_hits'])}，人工确认 {len(new_classified['confirmed'])}，不确定 {len(new_classified['unclear'])}，误报/排除 {len(new_classified['rejected_falsepositive'])}。这些是人工逐条 reason/action 表面判断，不是因果归因；完整分类见 `old_contradiction_classification.json` 与 `new_contradiction_classification.json`。")
    lines += ["", "## D2−D1 实际差异", ""]
    for ex in d2_d1_examples:
        lines.append(f"- {ex['id']}：D1 probe={json.dumps(ex['d1_probe'], ensure_ascii=False)}；D2 probe={json.dumps(ex['d2_probe'], ensure_ascii=False)}；D1 actions/reasons={json.dumps(ex['d1_actions'], ensure_ascii=False)}；D2 actions/reasons={json.dumps(ex['d2_actions'], ensure_ascii=False)}。")
    lines += ["", "## 执行偏差与结论", "", "冻结前 3/12/49 的 scope smoke 曾因契约/代码修正废弃并重跑，相关 `pre_scope_v1_scope.jsonl` 与 `pre_scope_v1_stage_calls.jsonl` 已归档；冻结正式运行后不改写/重生成问题，也不依据评分选择 scope，冻结前废弃 smoke 与核验输入 Bug 尝试均计入审计成本。旧 calls 曾发生本轮记录误写历史路径，已按 `results/dr_rag_scoped_knowledge_20261210/call_migration_audit.json` 精确迁回并恢复历史 prefix，未重跑语义请求。", "", "D0 与知识版不能直接作知识增益因果比较，因为 D1/D2 仅覆盖人工批准的17题并带 scope gate；D1/D2 相对 D0 的变化主要反映门控/强制保留差异，不能归因于知识探测。scope 人工审查保留单候选、同名实体、版本/范围等残余歧义，literal 检查不等于语义零泄露。D2 本次没有优于 D1 的证据：严格配对 bootstrap 上界为 0；边界区间包含 0。停止继续叠加仲裁模块。", "", "逐题结果与 reasons/actions：`predictions.jsonl`、`scores.jsonl`、`mechanism_audit.jsonl`；scope 审计：`scope_audit.jsonl`；probe/verification 原始记录：`probe.jsonl`、`verification.jsonl`、`stage_calls.jsonl`。"]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": {m: {k: summary[m][k] for k in ("f1", "span_f1", "strict_EM")} for m in METHODS},
                     "approved_questions": report["scope"]["approved_questions"], "approved_groups": report["scope"]["approved_groups"],
                     "predictions": len(predictions), "scope_audits": len(scopes_audit), "report": str(DOC)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
