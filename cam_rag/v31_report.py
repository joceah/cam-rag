"""Offline evaluation; annotations never enter the inference module."""
from collections import Counter
import json
from cam_rag.transfer import ROOT, read_rows
from cam_rag.evaluate import faith_metrics
import cam_rag.transfer_report as base

OUT = ROOT / "results/cam_v31_dev50_20261209"
HIST = ROOT / "results/ramdocs_transfer_dev50_20261209"
METHODS = ("standard", "mmr", "madam_rag", "faithful_rag", "astute_rag", "cam_rag", "no_tree", "a0", "a1")

def merged(directory):
    rows = {}
    paths = [directory / "predictions.jsonl", directory / "predictions_recovered.jsonl"]
    paths += sorted(directory.glob("predictions_recovered_r*.jsonl"), key=lambda p: int(p.stem.split("_r")[-1]))
    for path in paths:
        for row in read_rows(path):
            rows[row["id"], row["method"]] = row
    return list(rows.values())

def audit(example, row):
    trace = row.get("cam_trace", {})
    index = trace.get("evidence_index", {})
    claims = index.get("claims", [])
    gold, wrong, _, _, minority = base.annotations(example)
    original = base.answer_set([c["answer"] for c in trace.get("claims", [])])
    retained = base.answer_set([c["answer"] for c in claims if c["verdict"] != "excluded"])
    active = base.answer_set([c["answer"] for c in claims if c["verdict"] == "active"])
    removed = base.answer_set([c["answer"] for c in claims if c["verdict"] == "excluded"])
    recovered = base.answer_set([c["answer"] for c in trace.get("recovered_claims", [])])
    predicted = set() if row["prediction"]["parse_error"] else base.answer_set([a["answer"] for a in row["prediction"]["answers"]])
    final = next((c for c in trace.get("calls", []) if c["stage"] == "flat_generation"), {})
    return {"id": row["id"], "method": row["method"], "states": dict(Counter(c["verdict"] for c in claims)),
            "recovered_claims": len(trace.get("recovered_claims", [])), "gold_n": len(gold),
            "original_gold": sorted(original & gold), "retained_gold": sorted(retained & gold),
            "active_gold": sorted(active & gold), "recovered_new_gold": sorted((recovered & gold) - original),
            "gold_lost": sorted((original & gold) - retained) if index else [],
            "excluded_gold_surface": sorted(removed & gold),
            "arbitration_complete": bool(index), "failure_reason": row["prediction"]["parse_error"],
            "original_wrong": sorted(original & wrong), "retained_wrong": sorted(retained & wrong),
            "excluded_wrong": sorted(removed & wrong), "generated_wrong": sorted(predicted & wrong),
            "excluded_still_generated": sorted(removed & predicted),
            "uncertain_still_generated": sorted(predicted & base.answer_set([c["answer"] for c in claims if c["verdict"] == "uncertain"])),
            "minority_retained": sorted(retained & minority),
            "index_in_final_prompt": bool(index) and json.dumps(index, ensure_ascii=False) in final.get("prompt", ""),
            "originals_in_final_prompt": bool(final) and all(d["text"] in final["prompt"] for d in example["evidence"]),
            "final_prompt_chars": len(final.get("prompt", "")),
            "unresolved_forwarded": trace.get("unresolved_noise_forwarded", False),
            "recovered_answers": sorted(recovered), "excluded_answers": sorted(removed)}

def main():
    ids = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))["ids"]
    examples = {r["id"]: r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl") if r["id"] in ids}
    faith = {r["id"]: r for r in read_rows(ROOT / "data/normalized/faitheval/inconsistent/test.jsonl")}
    historical, current = merged(HIST), merged(OUT)
    scores = [base.score_row(examples[r["id"]], r) for r in historical + current if r["id"] in examples]
    summary = {m: base.aggregate([s for s in scores if s["method"] == m]) for m in METHODS if any(s["method"] == m for s in scores)}
    audits = [audit(examples[r["id"]], r) for r in current if r["id"] in examples]
    calls = read_rows(OUT / "calls.jsonl")
    costs = {m: base.cost_summary([c for c in calls if c["method"] == m and c["id"] in examples]) for m in ("a0", "a1")}
    logical = {m: base.cost_summary([c for r in current if r["id"] in examples and r["method"] == m
                                    for c in r.get("cam_trace", {}).get("calls", [])]) for m in ("a0", "a1")}
    shared = base.cost_summary([c for r in historical if r["id"] in examples and r["method"] == "cam_rag"
                               for c in r.get("cam_trace", {}).get("calls", []) if c["stage"].startswith("answer_extraction:")])
    faith_scores = [{"id": r["id"], "method": r["method"], "parse_error": r["prediction"]["parse_error"],
                     **faith_metrics(faith[r["id"]], r["prediction"])} for r in historical + current if r["id"] in faith]
    audit_summary = {}
    for m in ("a0", "a1"):
        aa = [a for a in audits if a["method"] == m]
        keys = ("original_gold", "retained_gold", "active_gold", "recovered_new_gold", "gold_lost", "excluded_gold_surface",
                "original_wrong", "retained_wrong", "excluded_wrong", "generated_wrong", "excluded_still_generated",
                "uncertain_still_generated", "minority_retained")
        audit_summary[m] = {"n": len(aa), **{k: sum(len(a[k]) for a in aa) for k in keys},
                            "states": dict(sum((Counter(a["states"]) for a in aa), Counter())),
                            **{k: sum(a[k] for a in aa) for k in ("recovered_claims", "index_in_final_prompt", "originals_in_final_prompt", "final_prompt_chars")}}
    outputs = {"summary.json": summary, "scores.json": scores, "arbitration_audit.json": audits,
               "audit_summary.json": audit_summary, "faitheval_scores.json": faith_scores,
               "costs.json": {"actual_ramdocs": costs, "standalone_logical_ramdocs": logical,
                              "shared_extraction_logical": shared,
                              "actual_faithcheck": base.cost_summary([c for c in calls if c["id"] in faith]),
                              "actual_all": base.cost_summary(calls),
                              "price_note": "estimate uses migration-report rates, not a verified bill"}}
    for name, data in outputs.items():
        if name == "costs.json" and (OUT / "execution_notes.json").exists():
            data["unreturned_inflight_usage_unknown"] = True
            data["actual_all"]["tokens_are_lower_bound"] = True
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({m: {k: s[k] for k in ("n", "strict_EM", "f1", "span_f1", "wrong_adopted", "failed")}
                      for m, s in summary.items()}, ensure_ascii=False))

if __name__ == "__main__":
    main()
