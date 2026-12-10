"""Discovery--Challenge RAG experiment on the frozen RAMDocs-50 set.

Discovery is one independent evidence-only generation.  C1 and C2 receive the
same candidate/support/document payload and differ only in their instruction.
The only permitted Challenge operation is deleting an existing candidate.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

from jsonschema import ValidationError, validate

from cam_rag.method.config import StageOutputError
from cam_rag.method.output_protocol import decode_object, format_request
from cam_rag.baselines.prompts import fragments
from cam_rag.transfer import (ROOT, RecordedClient, append, inference_view,
                               load_api_settings, read_rows)
import cam_rag.transfer as transfer
from cam_rag.transfer_report import normalize

OUT = ROOT / "results/dr_rag_discovery_challenge_20261210"
IDS = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))["ids"]
SMOKE_IDS = ["ramdocs:test:3", "ramdocs:test:12", "ramdocs:test:49"]
METHODS = ("c1", "c2")
PROTOCOL = "dr-rag-discovery-challenge-20261210-v3"
MODEL_RE = re.compile(r"qwen(?:/|-)??3\.5[-/]?9b", re.I)

DISCOVERY_SCHEMA = {
    "type": "object",
    "properties": {"answers": {"type": "array", "items": {
        "type": "object", "properties": {
            "answer": {"type": "string", "minLength": 1, "maxLength": 512},
            "citations": {"type": "array", "items": {"type": "string"}},
            "quotes": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
        }, "required": ["answer", "citations", "quotes"], "additionalProperties": False
    }}},
    "required": ["answers"], "additionalProperties": False,
}

CHALLENGE_SCHEMA = {
    "type": "object",
    "properties": {
        "keep_ids": {"type": "array", "items": {"type": "string"}},
        "deletions": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "reason": {"type": "string", "minLength": 1, "maxLength": 1000},
        }, "required": ["id", "reason"], "additionalProperties": False}},
    }, "required": ["keep_ids", "deletions"], "additionalProperties": False,
}


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _freeze(path, text):
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"frozen file changed: {path.name}")
    path.write_text(text, encoding="utf-8")


def examples():
    source = {r["id"]: r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl")}
    if set(IDS) - set(source):
        raise ValueError("fixed-50 input is incomplete")
    return [source[i] for i in IDS]


def _norm_ws(text):
    return " ".join(str(text).split())


def _quote_audit(item, bundle):
    docs = {d["id"]: d for d in bundle["evidence"]}
    bad_citations = []
    for c in item.get("citations", []):
        m = re.fullmatch(r"Fragment ([1-9][0-9]*)", str(c))
        if not m or int(m.group(1)) > len(bundle["evidence"]):
            bad_citations.append(c)
    if not item.get("citations"):
        bad_citations.append("<missing>")
    citation_ids = []
    for c in item.get("citations", []):
        m = re.fullmatch(r"Fragment ([1-9][0-9]*)", str(c))
        if m and int(m.group(1)) <= len(bundle["evidence"]):
            citation_ids.append(bundle["evidence"][int(m.group(1)) - 1]["id"])
    text_pool = [docs[i]["text"] for i in citation_ids] if citation_ids else [d["text"] for d in bundle["evidence"]]
    bad_quotes = [q for q in item.get("quotes", [])
                  if not any(_norm_ws(q) in _norm_ws(t) for t in text_pool)]
    return {"bad_citations": bad_citations, "bad_quotes": bad_quotes,
            "citation_ids": citation_ids, "quote_count": len(item.get("quotes", []))}


def _candidate_list(data, bundle):
    """Assign A-IDs in response order; only strict-normalized duplicates merge."""
    by_key = {}
    duplicates = []
    audits = []
    for raw in data.get("answers", []):
        answer = str(raw.get("answer", "")).strip()
        key = normalize(answer)
        if not key or key == "unknown":
            continue
        audit = _quote_audit(raw, bundle)
        if audit["bad_citations"] or audit["bad_quotes"] or not raw.get("quotes"):
            audits.append({"answer": answer, **audit})
        if key in by_key:
            candidate = by_key[key]
            duplicates.append({"answer": answer, "merged_into": candidate["id"]})
            for field in ("citations", "quotes"):
                for value in raw.get(field, []):
                    if value not in candidate[field]:
                        candidate[field].append(value)
            candidate["quote_audits"].append(audit)
            continue
        candidate = {"id": f"A{len(by_key) + 1}", "answer": answer, "normal_form": key,
                     "citations": list(dict.fromkeys(raw.get("citations", []))),
                     "quotes": list(dict.fromkeys(raw.get("quotes", []))),
                     "quote_audits": [audit]}
        by_key[key] = candidate
    return list(by_key.values()), duplicates, audits


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    exs = examples()
    bundles = [inference_view(e) for e in exs]
    serialized = "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bundles)
    _freeze(OUT / "discovery_inputs.jsonl", serialized)
    protocol = {
        "version": PROTOCOL, "dataset": "ramdocs", "ids": IDS, "smoke_ids": SMOKE_IDS,
        "model_requirement": "Qwen3.5-9B (verified at runtime)", "temperature": 0, "top_p": 1,
        "enable_thinking": False, "max_tokens": 2048, "format_retry_max": 1,
        "discovery": "one independent request with query/query_context/full evidence only",
        "challenge": "C1 ordinary verification; C2 active rebuttal; same candidate/support/full-document payload",
        "challenge_operation": "keep existing IDs or delete with a nonempty reason; no rewrites/additions",
        "candidate_ids": "A1... assigned in response order; strict-normalized duplicates only are merged",
        "quote_policy": "quotes are citation-location audit only; quote mismatch never deletes an answer",
        "retry_policy": "RecordedClient length retry once; format-only retry once; no score retry",
        "labels_excluded": ["references", "wrong_answers", "document_labels", "scores", "oracle"],
        "new_semantic_requests_expected": 150,
    }
    _freeze(OUT / "protocol.json", json.dumps(protocol, ensure_ascii=False, indent=2))
    print(json.dumps({"questions": len(bundles), "smoke_ids": SMOKE_IDS}, ensure_ascii=False))


def _discovery_prompt(bundle):
    payload = {"question": bundle["query"], "query_context": bundle["query_context"],
               "original_evidence": fragments(bundle["evidence"])}
    instruction = (
        "Discovery reader: independently read the complete evidence and enumerate every reasonable "
        "answer compatible with the question and its interpretations. Do not certify truth with a "
        "majority, compare other answers, or perform a challenge. For each concise answer, cite "
        "only original Fragment N labels and give one or more exact verbatim supporting quotes from "
        "those fragments. Quotes are for locating support and must be contiguous substrings after "
        "whitespace normalization. Do not include unsupported alternatives. Return only the JSON "
        "object {\"answers\":[{\"answer\":\"...\",\"citations\":[\"Fragment N\"],\"quotes\":[\"verbatim\"]}]}.")
    return instruction + "\nINPUT:\n" + json.dumps(payload, ensure_ascii=False)


def _challenge_payload(bundle, candidates):
    return {"question": bundle["query"], "query_context": bundle["query_context"],
            "original_evidence": fragments(bundle["evidence"]),
            "candidates": [{k: c[k] for k in ("id", "answer", "citations", "quotes")} for c in candidates]}


def _challenge_prompt(bundle, candidates, method):
    common = ("Relevant internal knowledge may assist factual judgment, but uncertainty is not proof of error. "
              "Retain valid minority and alternative interpretations. Do not delete solely because another "
              "answer differs or because a majority is absent; there is no deletion quota, and truth certification "
              "is not required. ")
    instruction = {
        "c1": ("Ordinary verification: inspect each existing candidate for correctness, appropriateness, "
                "and support using the question, all original evidence, and relevant internal knowledge. "
                "Keep a candidate unless there is a concrete reason it should be removed. You may delete "
                "candidates only; do not rewrite or add them."),
        "c2": ("Active rebuttal: for every existing candidate, actively seek evidence or relevant internal "
                "knowledge of entity/" 
                "relationship mismatch, scope or range mismatch, missing support, or factual contradiction. "
                "Delete only when a concrete reason is found; do not rewrite or add candidates."),
    }[method]
    payload = _challenge_payload(bundle, candidates)
    return (common + instruction + "\nFor every deleted ID provide a specific reason. The deletions array must contain ONLY IDs being deleted; "
            "never put a kept ID in deletions and never use a 'No deletion' reason. Every candidate must appear exactly once "
            "in either keep_ids or deletions. Return only {\"keep_ids\":[\"A1\"],\"deletions\":[{\"id\":\"A2\",\"reason\":\"...\"}]} .\nINPUT:\n"
            + json.dumps(payload, ensure_ascii=False))


def _fingerprint(prompt, schema, model):
    payload = {"prompt": prompt, "schema": schema, "model": model, "temperature": 0,
               "top_p": 1, "enable_thinking": False, "max_tokens": 2048}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _request(client, trace, stage, prompt_text, schema, parser, validation_schema):
    parser_fn = parser
    def request(name, text, budget, wire_schema, validation, parser=None):
        response = client.generate(text, budget, wire_schema)
        trace["calls"].append({"stage": name, "response": response})
        if response.get("finish_reason") != "stop":
            raise StageOutputError("incomplete response")
        data = parser_fn(response["text"])
        try:
            validate(data, validation)
        except ValidationError as exc:
            raise StageOutputError(exc.message) from exc
        return data, response
    return format_request(request, trace, stage, prompt_text, 2048, schema, validation_schema)


def _settings():
    settings = load_api_settings()
    model = settings.get("model", "")
    if not MODEL_RE.search(model):
        raise ValueError(f"configured model is not Qwen3.5-9B: {model}")
    return settings


def _usage(responses):
    return {k: sum(r.get("usage", {}).get(k, 0) for r in responses)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")}


def _discovery_one(bundle):
    started = time.perf_counter()
    method = "discovery"
    client = RecordedClient(bundle["id"], method)
    text = _discovery_prompt(bundle)
    trace = {"calls": []}
    responses = []
    try:
        data, normalized = _request(client, trace, "discovery", text, DISCOVERY_SCHEMA,
                                    decode_object, DISCOVERY_SCHEMA)
        responses = [x["response"] for x in trace["calls"]]
        candidates, duplicates, quote_audits = _candidate_list(data, bundle)
        result = {"id": bundle["id"], "dataset": "ramdocs", "method": method,
                  "prompt": text, "raw_response": responses[-1]["text"],
                  "raw_responses": [r["text"] for r in responses], "raw_data": data,
                  "candidates": candidates, "duplicates": duplicates,
                  "quote_audits": quote_audits, "prediction": {"answers": [
                      {"answer": c["answer"], "citations": c["citations"]} for c in candidates],
                      "final_answer": "; ".join(c["answer"] for c in candidates), "parse_error": None},
                  "generation_attempts": len(responses), "format_retry": len(responses) > 1,
                  "usage": _usage(responses), "llm_calls": len(responses), "http_errors": 0,
                  "protocol": PROTOCOL, "request_fingerprint": _fingerprint(text, DISCOVERY_SCHEMA, transfer.API_SETTINGS["model"]),
                  "engineering_status": "success", "total_ms": 1000 * (time.perf_counter() - started)}
    except Exception as exc:
        responses = [x["response"] for x in trace["calls"] if "response" in x]
        error = f"{type(exc).__name__}: {exc}"
        result = {"id": bundle["id"], "dataset": "ramdocs", "method": method,
                  "prompt": text, "raw_response": responses[-1]["text"] if responses else None,
                  "raw_responses": [r["text"] for r in responses], "candidates": [], "duplicates": [],
                  "quote_audits": [], "prediction": {"answers": [], "final_answer": "", "parse_error": error},
                  "generation_attempts": len(responses), "format_retry": len(responses) > 1,
                  "usage": _usage(responses), "llm_calls": len(responses), "http_errors": int(not responses),
                  "protocol": PROTOCOL, "request_fingerprint": _fingerprint(text, DISCOVERY_SCHEMA, transfer.API_SETTINGS["model"]),
                  "engineering_status": "failed", "error": error,
                  "total_ms": 1000 * (time.perf_counter() - started)}
    append(OUT / "discovery.jsonl", result)
    return result


def _challenge_one(bundle, discovery, method):
    started = time.perf_counter()
    candidates = discovery.get("candidates", [])
    text = _challenge_prompt(bundle, candidates, method)
    payload = _challenge_payload(bundle, candidates)
    input_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    client = RecordedClient(bundle["id"], method)
    trace = {"calls": []}
    responses = []
    all_ids = [c["id"] for c in candidates]
    def parse_challenge(raw_text):
        data = decode_object(raw_text)
        keep = list(data.get("keep_ids", []))
        deleted = [d.get("id") for d in data.get("deletions", [])]
        if (len(set(keep)) != len(keep) or len(set(deleted)) != len(deleted)
                or set(keep) | set(deleted) != set(all_ids)
                or set(keep) & set(deleted)
                or any(i not in all_ids for i in keep + deleted)):
            raise StageOutputError("challenge IDs must partition existing candidate IDs")
        return data
    try:
        data, normalized = _request(client, trace, "challenge", text, CHALLENGE_SCHEMA,
                                    parse_challenge, CHALLENGE_SCHEMA)
        responses = [x["response"] for x in trace["calls"]]
        keep = list(data["keep_ids"])
        deletions = list(data["deletions"])
        deleted = [d["id"] for d in deletions]
        if (len(set(keep)) != len(keep) or len(set(deleted)) != len(deleted)
                or set(keep) | set(deleted) != set(all_ids)
                or set(keep) & set(deleted)
                or any(i not in all_ids for i in keep + deleted)):
            raise StageOutputError("challenge IDs must partition existing candidate IDs")
        selected = [c for c in candidates if c["id"] in set(keep)]
        prediction = {"answers": [{"answer": c["answer"], "citations": c["citations"]} for c in selected],
                      "final_answer": "; ".join(c["answer"] for c in selected), "parse_error": None}
        result = {"id": bundle["id"], "dataset": "ramdocs", "method": method,
                  "prompt": text, "input_payload": payload, "input_sha256": input_hash,
                  "raw_response": responses[-1]["text"], "raw_responses": [r["text"] for r in responses],
                  "keep_ids": keep, "deletions": deletions, "prediction": prediction,
                  "generation_attempts": len(responses), "format_retry": len(responses) > 1,
                  "usage": _usage(responses), "llm_calls": len(responses), "http_errors": 0,
                  "protocol": PROTOCOL, "request_fingerprint": _fingerprint(text, CHALLENGE_SCHEMA, transfer.API_SETTINGS["model"]),
                  "engineering_status": "success", "total_ms": 1000 * (time.perf_counter() - started)}
    except Exception as exc:
        responses = [x["response"] for x in trace["calls"] if "response" in x]
        error = f"{type(exc).__name__}: {exc}"
        result = {"id": bundle["id"], "dataset": "ramdocs", "method": method,
                  "prompt": text, "input_payload": payload, "input_sha256": input_hash,
                  "raw_response": responses[-1]["text"] if responses else None,
                  "raw_responses": [r["text"] for r in responses], "keep_ids": [], "deletions": [],
                  "prediction": {"answers": [], "final_answer": "", "parse_error": error},
                  "generation_attempts": len(responses), "format_retry": len(responses) > 1,
                  "usage": _usage(responses), "llm_calls": len(responses), "http_errors": int(not responses),
                  "protocol": PROTOCOL, "request_fingerprint": _fingerprint(text, CHALLENGE_SCHEMA, transfer.API_SETTINGS["model"]),
                  "engineering_status": "failed", "error": error,
                  "total_ms": 1000 * (time.perf_counter() - started)}
    append(OUT / "challenge.jsonl", result)
    return result


def _blocked_challenge(bundle, discovery, method):
    """Record dependency failure without issuing a misleading empty-input call."""
    candidates = []
    payload = _challenge_payload(bundle, candidates)
    text = _challenge_prompt(bundle, candidates, method)
    input_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    error = "blocked_by_discovery: Discovery engineering failure"
    row = {"id": bundle["id"], "dataset": "ramdocs", "method": method,
           "prompt": text, "input_payload": payload, "input_sha256": input_hash,
           "raw_response": None, "raw_responses": [], "keep_ids": [], "deletions": [],
           "prediction": {"answers": [], "final_answer": "", "parse_error": error},
           "generation_attempts": 0, "format_retry": False,
           "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
           "llm_calls": 0, "http_errors": 0, "protocol": PROTOCOL,
           "request_fingerprint": _fingerprint(text, CHALLENGE_SCHEMA, transfer.API_SETTINGS["model"]),
           "engineering_status": "blocked_by_discovery", "error": error, "total_ms": 0.0}
    append(OUT / "challenge.jsonl", row)
    return row


def _saved(path):
    return {(r["id"], r["method"]): r for r in read_rows(path)}


def run_phase(phase, workers):
    bundles = {r["id"]: r for r in read_rows(OUT / "discovery_inputs.jsonl")}
    if set(bundles) != set(IDS):
        raise ValueError("discovery input manifest incomplete")
    transfer.OUT = OUT
    transfer.API_SETTINGS = _settings()
    transfer.RUN_PHASE = phase
    service = {k: v for k, v in transfer.API_SETTINGS.items() if k != "api_key"}
    service_path = OUT / "service.json"
    _freeze(service_path, json.dumps(service, ensure_ascii=False, indent=2))
    discovery = _saved(OUT / "discovery.jsonl")
    challenge = _saved(OUT / "challenge.jsonl")
    selected = SMOKE_IDS if phase == "smoke" else IDS
    if phase == "run":
        for qid in SMOKE_IDS:
            row = discovery.get((qid, "discovery"))
            if row is None:
                raise ValueError("fixed smoke Discovery record is required before full run")
            for method in METHODS:
                row = challenge.get((qid, method))
                if row is None:
                    raise ValueError("fixed smoke Challenge record is required before full run")
    missing_d = [bundles[i] for i in selected if (i, "discovery") not in discovery]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_discovery_one, missing_d):
            discovery[row["id"], "discovery"] = row
    blocked = []
    jobs = []
    for i in selected:
        drow = discovery[i, "discovery"]
        if drow.get("engineering_status") != "success":
            for method in METHODS:
                if (i, method) not in challenge:
                    blocked.append((bundles[i], drow, method))
            continue
        for method in METHODS:
            if (i, method) not in challenge:
                jobs.append((bundles[i], drow, method))
    for bundle, drow, method in blocked:
        row = _blocked_challenge(bundle, drow, method)
        challenge[row["id"], row["method"]] = row
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(lambda job: _challenge_one(*job), jobs):
            challenge[row["id"], row["method"]] = row
    write_json("run_manifest.json", {"phase": phase, "selected_ids": selected,
                                     "discovery_rows": len(discovery), "challenge_rows": len(challenge),
                                     "semantic_stage_records": len(read_rows(OUT / "calls.jsonl")),
                                     "failed_discovery": sum(r.get("engineering_status") != "success" for r in discovery.values()),
                                     "failed_challenge": sum(r.get("engineering_status") != "success" for r in challenge.values())})
    print(json.dumps({"phase": phase, "discovery_completed": len(missing_d), "challenge_completed": len(jobs),
                      "failed": sum(r.get("engineering_status") != "success" for r in [*discovery.values(), *challenge.values()]),
                      "output": str(OUT)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "smoke", "run"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        run_phase(args.phase, args.workers)


if __name__ == "__main__":
    main()
