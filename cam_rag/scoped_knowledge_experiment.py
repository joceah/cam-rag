"""Scoped-knowledge verification built on the frozen Discovery-50 output.

The first phase constructs opaque local questions and scope anchors.  Smoke
stops after scope construction so the questions can be reviewed for leakage.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time

from jsonschema import ValidationError, validate

from cam_rag.method.config import StageOutputError
from cam_rag.method.output_protocol import decode_object, format_request
from cam_rag.baselines.prompts import fragments
from cam_rag.transfer import ROOT, RecordedClient, append, load_api_settings, read_rows
import cam_rag.transfer as transfer
from cam_rag.transfer_report import normalize

OUT = ROOT / "results/dr_rag_scoped_knowledge_20261210"
SOURCE = ROOT / "results/dr_rag_discovery_challenge_20261210"
IDS = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))["ids"]
SMOKE_IDS = ["ramdocs:test:3", "ramdocs:test:12", "ramdocs:test:49"]
PROTOCOL = "dr-rag-scoped-knowledge-20261210-v2"
MODEL_RE = re.compile(r"qwen(?:/|-)??3\.5[-/]?9b", re.I)

SCOPE_SCHEMA = {"type": "object", "properties": {
    "groups": {"type": "array", "items": {"type": "object", "properties": {
        "question": {"type": "string", "minLength": 1, "maxLength": 512},
        "scope_anchors": {"type": "array", "items": {"type": "object", "properties": {
            "fragment": {"type": "string"}, "quote": {"type": "string", "minLength": 1}
        }, "required": ["fragment", "quote"], "additionalProperties": False}, "minItems": 1},
        "candidate_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1}
    }, "required": ["question", "scope_anchors", "candidate_ids"], "additionalProperties": False}},
    "unprobeable": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "reason": {"type": "string", "minLength": 1, "maxLength": 500}
    }, "required": ["id", "reason"], "additionalProperties": False}}
}, "required": ["groups", "unprobeable"], "additionalProperties": False}

ACTION_ITEM = {"type": "object", "properties": {
    "reason": {"type": "string", "minLength": 1, "maxLength": 500},
    "action": {"type": "string", "enum": ["keep", "delete"]}
}, "required": ["reason", "action"], "additionalProperties": False}


def _write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _freeze(path, text):
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"frozen file changed: {path.name}")
    path.write_text(text, encoding="utf-8")


def _settings():
    settings = load_api_settings()
    if not MODEL_RE.search(settings.get("model", "")):
        raise ValueError(f"configured model is not Qwen3.5-9B: {settings.get('model')}")
    return settings


def _bundles():
    inputs = {r["id"]: r for r in read_rows(SOURCE / "discovery_inputs.jsonl")}
    discoveries = {r["id"]: r for r in read_rows(SOURCE / "discovery.jsonl")}
    if set(inputs) != set(IDS) or set(discoveries) != set(IDS):
        raise ValueError("frozen Discovery input/output incomplete")
    result = {}
    for qid in IDS:
        d = discoveries[qid]
        result[qid] = {"id": qid, "query": inputs[qid]["query"], "query_context": inputs[qid]["query_context"],
                       "evidence": inputs[qid]["evidence"],
                       "candidates": d.get("candidates", []) if d.get("engineering_status") == "success" else [],
                       "discovery_status": d.get("engineering_status", "failed")}
    return result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = _bundles()
    _freeze(OUT / "frozen_inputs.jsonl", "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in bundles.values()))
    protocol = {"version": PROTOCOL, "dataset": "ramdocs", "ids": IDS, "smoke_ids": SMOKE_IDS,
                "source": "dr_rag_discovery_challenge_20261210/discovery.jsonl + discovery_inputs.jsonl",
                "stages": ["scope", "d0_verify", "d1_probe", "d2_probe", "d1_verify", "d2_verify"],
                "max_semantic_requests": 300, "temperature": 0, "top_p": 1,
                "enable_thinking": False, "max_tokens": 2048, "format_retry_max": 1,
                "probe": "D1 receives complete documents; D2 receives closed-book local questions only",
                "verification": "D0/D1/D2 receive complete documents+candidates; D1/D2 differ only in probe results",
                "labels_excluded": ["references", "wrong_answers", "document_labels", "scores", "oracle"]}
    _freeze(OUT / "protocol.json", json.dumps(protocol, ensure_ascii=False, indent=2))
    _write("service.json", {k: v for k, v in _settings().items() if k != "api_key"})
    print(json.dumps({"questions": len(bundles), "smoke_ids": SMOKE_IDS, "max_semantic_requests": 300}, ensure_ascii=False))


def _scope_prompt(bundle):
    payload = {"original_question": bundle["query"], "query_context": bundle["query_context"],
               "candidates": [{k: c[k] for k in ("id", "answer", "citations", "quotes")} for c in bundle["candidates"]],
               "original_evidence": fragments(bundle["evidence"])}
    return ("Construct local verification questions for groups of candidates that share one factual scope. "
            "Only extract entity, relationship, time, version, or range facts explicitly grounded in the "
            "original evidence. Each candidate may have its own local scope; when several candidates share a "
            "factual scope, group them when useful, while candidates with no reliable scope go in unprobeable. Do not cluster "
            "answers or build a condition tree. A local question must not contain any target answer, competing "
            "answer, candidate ID, support quote, original passage, or reasoning; it should ask only a small "
            "factual question whose answer would help verify the candidates. Keep one candidate in exactly one "
            "group or unprobeable. Scope anchors must be exact substrings of original fragments. Return only "
            "the specified JSON object.\nINPUT:\n" + json.dumps(payload, ensure_ascii=False))


def _record_stage(client, stage, response, prompt):
    row = {"id": client.example_id, "method": client.method, "stage": stage,
           "prompt": prompt, "response": response,
           "request_fingerprint": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}
    append(OUT / "stage_calls.jsonl", row)


def _request(client, trace, stage, prompt, schema, parser=decode_object, validation_schema=None):
    parser_fn = parser
    def request(name, text, budget, wire_schema, validation, parser=None):
        response = client.generate(text, budget, wire_schema)
        trace["calls"].append({"stage": name, "response": response})
        _record_stage(client, name, response, text)
        if response.get("finish_reason") != "stop":
            raise StageOutputError("incomplete response")
        data = parser_fn(response["text"])
        try:
            validate(data, validation)
        except ValidationError as exc:
            raise StageOutputError(exc.message) from exc
        return data, response
    return format_request(request, trace, stage, prompt, 2048, schema, validation_schema or schema)


def _valid_fragment(fragment, n):
    m = re.fullmatch(r"Fragment ([1-9][0-9]*)", str(fragment))
    return m is not None and int(m.group(1)) <= n


def _norm_leak(text):
    return normalize(str(text))


def _norm_ws(text):
    return " ".join(str(text).split())


def _literal_match(needle, haystack):
    needle = _norm_leak(needle)
    haystack = _norm_leak(haystack)
    return bool(needle) and re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack) is not None


def _literal_leaks(question, candidates, anchors):
    q = _norm_leak(question)
    leaks = []
    for c in candidates:
        if _literal_match(c["answer"], question):
            leaks.append({"type": "answer", "candidate_id": c["id"], "value": c["answer"]})
        if _literal_match(c["id"], question):
            leaks.append({"type": "candidate_id", "candidate_id": c["id"]})
        for quote in c.get("quotes", []):
            if _literal_match(quote, question):
                leaks.append({"type": "support_quote", "candidate_id": c["id"], "value": quote})
    for a in anchors:
        if _literal_match(a.get("quote", ""), question):
            leaks.append({"type": "anchor_quote", "value": a["quote"]})
    return leaks


def _assign_scope(bundle, data):
    ids = {c["id"] for c in bundle["candidates"]}
    seen = set()
    groups, audits = [], []
    invalid = False
    unprobeable = {}
    raw_unprobeable = data.get("unprobeable", [])
    if len({x.get("id") for x in raw_unprobeable}) != len(raw_unprobeable):
        invalid = True
    for x in raw_unprobeable:
        if x.get("id") in ids and x.get("id") not in unprobeable:
            unprobeable[x["id"]] = x["reason"]
        else:
            invalid = True
    for raw in data.get("groups", []):
        group_ids = list(raw["candidate_ids"])
        if len(set(group_ids)) != len(group_ids) or any(i not in ids or i in seen for i in group_ids):
            invalid = True
            continue
        anchors = raw["scope_anchors"]
        anchor_audit = []
        for anchor in anchors:
            ok_fragment = _valid_fragment(anchor["fragment"], len(bundle["evidence"]))
            fragment_index = int(re.fullmatch(r"Fragment ([0-9]+)", anchor["fragment"]).group(1)) - 1 if ok_fragment else -1
            ok_quote = ok_fragment and _norm_ws(anchor["quote"]) in _norm_ws(bundle["evidence"][fragment_index]["text"])
            anchor_audit.append({**anchor, "valid_substring": bool(ok_quote)})
        literal = _literal_leaks(raw["question"], [c for c in bundle["candidates"] if c["id"] in group_ids], anchors)
        audits.append({"raw_group": raw, "anchor_audit": anchor_audit, "literal_leaks": literal,
                       "semantic_review_required": True})
        group_invalid = any(not a["valid_substring"] for a in anchor_audit) or bool(literal)
        if group_invalid:
            reason = "scope group rejected: invalid anchor or literal leakage"
            for i in group_ids:
                unprobeable[i] = reason
        else:
            pid = f"P{len(groups) + 1}"
            seen.update(group_ids)
            groups.append({"id": pid, "question": raw["question"], "scope_anchors": anchors,
                           "candidate_ids": group_ids})
    if (set(unprobeable) - ids or seen & set(unprobeable)
            or any(i not in seen and i not in unprobeable for i in ids)):
        invalid = True
    if invalid:
        # A leaked or structurally incomplete scope is rejected as a whole;
        # preserving candidates is a dependency outcome, not a semantic delete.
        groups = []
        unprobeable = {i: "scope rejected: anchor/question leakage or incomplete mapping" for i in ids}
        status = "rejected_scope"
    else:
        status = "success"
    return {"status": status, "groups": groups,
            "unprobeable": [{"id": i, "reason": r} for i, r in unprobeable.items()],
            "audits": audits, "candidate_count": len(ids)}


def _scope_one(bundle):
    transfer.OUT = OUT
    client = RecordedClient(bundle["id"], "scope")
    prompt = _scope_prompt(bundle)
    trace = {"calls": []}
    started = time.perf_counter()
    try:
        data, normalized = _request(client, trace, "scope", prompt, SCOPE_SCHEMA)
        assigned = _assign_scope(bundle, data)
        row = {"id": bundle["id"], "method": "scope", "prompt": prompt, "raw_response": trace["calls"][-1]["response"]["text"],
               "raw_responses": [x["response"]["text"] for x in trace["calls"]], "raw_data": data, **assigned,
               "generation_attempts": len(trace["calls"]), "format_retry": len(trace["calls"]) > 1,
               "usage": {k: sum(x["response"].get("usage", {}).get(k, 0) for x in trace["calls"]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "llm_calls": len(trace["calls"]), "engineering_status": "success" if assigned["status"] != "rejected_scope" else "rejected_scope",
               "total_ms": 1000 * (time.perf_counter() - started)}
    except Exception as exc:
        responses = [x["response"] for x in trace["calls"]]
        row = {"id": bundle["id"], "method": "scope", "prompt": prompt, "raw_response": responses[-1]["text"] if responses else None,
               "raw_responses": [x["text"] for x in responses], "status": "failed", "groups": [],
               "unprobeable": [{"id": c["id"], "reason": "scope engineering failure"} for c in bundle["candidates"]],
               "audits": [], "candidate_count": len(bundle["candidates"]), "engineering_status": "failed",
               "error": f"{type(exc).__name__}: {exc}", "generation_attempts": len(responses), "format_retry": len(responses) > 1,
               "usage": {k: sum(x.get("usage", {}).get(k, 0) for x in responses) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "llm_calls": len(responses), "total_ms": 1000 * (time.perf_counter() - started)}
    append(OUT / "scope.jsonl", row)
    return row


def _review_package(bundles, rows):
    out = []
    for qid in rows:
        row = rows[qid]
        out.append({"id": qid, "original_question": bundles[qid]["query"],
                    "candidate_map": {c["id"]: c["answer"] for c in bundles[qid]["candidates"]},
                    "status": row.get("status"), "candidate_count": len(bundles[qid]["candidates"]),
                    "groups": [{"pid": g["id"], "question": g["question"], "candidate_ids": g["candidate_ids"],
                                "scope_anchors": g["scope_anchors"]} for g in row.get("groups", [])],
                    "unprobeable": row.get("unprobeable", []), "audits": row.get("audits", [])})
    return out


def run_scope(phase, workers):
    transfer.API_SETTINGS = _settings()
    transfer.RUN_PHASE = phase
    bundles = _bundles()
    selected = SMOKE_IDS if phase == "smoke_scope" else IDS
    existing = {r["id"]: r for r in read_rows(OUT / "scope.jsonl")}
    jobs = [bundles[i] for i in selected if i not in existing]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_scope_one, jobs):
            existing[row["id"]] = row
    if phase == "smoke_scope":
        review = _review_package(bundles, {i: existing[i] for i in SMOKE_IDS})
        _write("scope_review_smoke.json", review)
        (OUT / "scope_review_smoke.md").write_text("\n".join(["# Scope smoke 审阅包", "",
            "以下仅列局部问题、候选ID、scope anchors 与泄露/结构审计；未复制完整原文。语义泄露仍需人工审阅。", ""] +
            [f"## {x['id']} ({x['status']})\n" + json.dumps(x, ensure_ascii=False, indent=2) for x in review]), encoding="utf-8")
    if phase == "scope_review":
        remaining = [i for i in IDS if i not in SMOKE_IDS]
        review = _review_package(bundles, {i: existing[i] for i in remaining})
        _write("scope_review_remaining47.json", review)
        (OUT / "scope_review_remaining47.md").write_text("\n".join(["# Scope remaining47 compact 审阅包", "",
            "仅列原问题、候选映射、局部问题、candidate IDs 与 scope anchors；不含完整原文与重复 audits。所有 semantic_review_required 项仍需人工检查。", ""] +
            [f"## {x['id']} ({x['status']})\n" + json.dumps({k: x[k] for k in ("original_question", "candidate_map", "groups", "unprobeable")}, ensure_ascii=False, indent=2) for x in review]), encoding="utf-8")
    print(json.dumps({"phase": phase, "completed": len(jobs), "scope_rows": len(existing),
                      "failed_or_rejected": sum(r.get("engineering_status") != "success" for r in existing.values()),
                      "review": str(OUT / "scope_review_smoke.md") if phase == "smoke_scope" else None}, ensure_ascii=False))


def _decisions():
    return {(r["qid"], r["pid"]): r for r in json.loads((OUT / "scope_review_decisions.json").read_text(encoding="utf-8"))}


APPROVED_PIDS = {
    12: ["P1"], 13: ["P1"], 16: ["P1"], 44: ["P1"], 57: ["P1"], 79: ["P1"],
    81: ["P1"], 110: ["P1"], 112: ["P1"], 125: ["P1"], 140: ["P1"], 142: ["P1"],
    216: ["P1"], 327: ["P2"], 332: ["P2", "P3"], 412: ["P1", "P2"],
    445: ["P1", "P2", "P3"]}

REJECTION_REASONS = {
    15: "依赖 provided docs/text；D2 闭卷无法独立回答。", 71: "依赖 provided docs/text；D2 闭卷无法独立回答。",
    258: "依赖 provided docs/text；D2 闭卷无法独立回答。", 194: "直接询问 Fragment 1 内容，D2 缺失原文。",
    101: "初版1987与葡语版1988为不同 version，不应共问葡语版。",
    111: "A1 是 Geraldton Town Council，A2 是 Western Australian Legislative Assembly 1900，不同 office。",
    114: "问出生日期而非 sport，且两个运动实体被约束到 Texans 一个人。",
    119: "只问 county 不问 population，两个不同 county 实体同一泛称 Pinehurst，作用域不清。",
    174: "目标答案中的 General Antiope/Wonder Woman 等事实直接出现在问题，问年份是 target 转移。",
    183: "依赖 candidate/artist of candidate，闭卷无法解指。", 308: "依赖 candidate/artist of candidate，闭卷无法解指。",
    377: "依赖 candidate/artist of candidate，闭卷无法解指。", 279: "显式写出目标导演 John M Stahl 且两个电影版本错并。",
    301: "footballer 直接泄露 sport，并改问 birthdate。", 302: "把 Captain David、Morrisville、Jesse Pickens 三个房子约束为一个实体。",
    366: "不同 Bloomer 生日共问 Asa 毕业年份，不共享事实/无关关系。", 379: "问题问日期却给出候选日期中的 1932，部分目标泄露。",
    445: "P4 为未知 bank、无地域的 West Township，不可靠定位。", 327: "P1 把 2000/2010 两候选同问 2000。",
    332: "P1 把 2010/2020 两候选同问 2010。", 49: "P1 唯一 scope anchor 仅为标题 Hiroyuki Miura (ice hockey)，未证实 drafted/1992 关系；P2 用出生日期+城市定位且不带姓名，唯一 anchor 仅 Sumo wrestler Hiroyuki Miura，未支撑日期城市限定。提供的锚引文不足以核实必要 scope，保守拒收。",
    3: "scope 构造工程失败，保留为 no_approved_scope。"
}


def write_review_decisions():
    bundles = _bundles()
    scopes = {r["id"]: r for r in read_rows(OUT / "scope.jsonl")}
    output = []
    for qid in IDS:
        number = int(qid.rsplit(":", 1)[1])
        row = scopes[qid]
        groups = row.get("groups", [])
        for group in groups:
            pid = group["id"]
            approved = pid in APPROVED_PIDS.get(number, [])
            output.append({"qid": qid, "pid": pid, "decision": "approve" if approved else "reject",
                           "reason": "人工答案盲化范围审查通过；不使用 gold/评分，不重写问题。" if approved else REJECTION_REASONS.get(number, "未列入批准清单，scope 保留但不用于 probe。"),
                           "question": group["question"],
                           "candidate_map": {c["id"]: c["answer"] for c in bundles[qid]["candidates"] if c["id"] in group["candidate_ids"]}})
        if not groups:
            output.append({"qid": qid, "pid": None, "decision": "reject",
                           "reason": REJECTION_REASONS.get(number, "无可审阅 scope group；保留原构造状态。"),
                           "question": None, "candidate_map": {}})
    _write("scope_review_decisions.json", output)
    approved_groups = sum(x["decision"] == "approve" for x in output)
    print(json.dumps({"decision_rows": len(output), "approved_groups": approved_groups,
                      "approved_questions": len({x["qid"] for x in output if x["decision"] == "approve"})}, ensure_ascii=False))


def _reviewed_scope(bundle, scope_row):
    decisions = _decisions()
    candidate_ids = {c["id"] for c in bundle["candidates"]}
    approved = []
    for group in scope_row.get("groups", []):
        decision = decisions.get((bundle["id"], group["id"]))
        expected_map = {c["id"]: c["answer"] for c in bundle["candidates"] if c["id"] in group["candidate_ids"]}
        bound = (decision and decision.get("question") == group["question"]
                 and decision.get("candidate_map") == expected_map)
        if decision and decision.get("decision") == "approve" and bound:
            approved.append(group)
    approved_ids = {i for g in approved for i in g["candidate_ids"]}
    unprobeable = {i: "not covered by an approved scope question" for i in candidate_ids - approved_ids}
    for item in scope_row.get("unprobeable", []):
        if item["id"] in candidate_ids:
            unprobeable[item["id"]] = item["reason"]
    for group in scope_row.get("groups", []):
        d = decisions.get((bundle["id"], group["id"]))
        if d and (d.get("decision") != "approve" or d.get("question") != group["question"]):
            for i in group["candidate_ids"]:
                unprobeable[i] = d["reason"]
    return {"groups": approved, "unprobeable": unprobeable}


def _probe_schema(groups):
    pids = [g["id"] for g in groups]
    return {"type": "object", "properties": {p: {"type": "string", "minLength": 1, "maxLength": 512} for p in pids},
            "required": pids, "additionalProperties": False}


def _probe_prompt(bundle, reviewed, method):
    payload = {"local_questions": [{"pid": g["id"], "question": g["question"]} for g in reviewed["groups"]]}
    if method == "d1_probe":
        payload["original_evidence"] = fragments(bundle["evidence"])
        rule = "Use the complete original evidence to answer each local question. If it cannot be answered reliably, return exact 'unknown'."
    else:
        rule = "Answer each local question only from your internal knowledge. If you cannot answer reliably, return exact 'unknown'; do not guess."
    return ("You are a scoped factual probe. Do not answer the original question, identify candidates, or mention "
            "candidate answers. Return one short answer or 'unknown' for each opaque P-ID. " + rule +
            " Return only the JSON object.\nINPUT:\n" + json.dumps(payload, ensure_ascii=False))


def _verify_schema(candidates, forced_keep):
    properties = {}
    for c in candidates:
        properties[c["id"]] = {"type": "object", "properties": {
            "reason": {"type": "string", "minLength": 1, "maxLength": 500},
            "action": {"type": "string", "enum": ["keep"] if c["id"] in forced_keep else ["keep", "delete"]}},
            "required": ["reason", "action"], "additionalProperties": False}
    return {"type": "object", "properties": properties,
            "required": [c["id"] for c in candidates], "additionalProperties": False}


VERIFY_INSTRUCTION = ("Verify each existing candidate against the original question and complete original evidence. "
                      "Relevant internal knowledge may assist factual judgment, but uncertainty, disagreement, or an "
                      "unknown probe is not evidence of error. Retain valid minority and alternative interpretations. "
                      "Delete only when a concrete correctness, entity, relation, scope, or support reason exists; "
                      "do not add or rewrite candidates and do not use a majority vote. Return one action and short reason "
                      "for every candidate. Forced-keep candidates must be kept because no reliable probe scope is available. "
                      "Return only the specified JSON object.")


def _verify_prompt(bundle, reviewed, method, probe_results, forced_keep):
    payload = {"original_question": bundle["query"], "query_context": bundle["query_context"],
               "original_evidence": fragments(bundle["evidence"]),
               "candidates": [{k: c[k] for k in ("id", "answer", "citations", "quotes")} for c in bundle["candidates"]]}
    if method != "d0_verify":
        payload["local_questions"] = [{"pid": g["id"], "question": g["question"], "candidate_ids": g["candidate_ids"]}
                                      for g in reviewed["groups"]]
        payload["probe_results"] = probe_results
        payload["forced_keep"] = {i: reviewed["unprobeable"][i] for i in sorted(forced_keep)}
    return VERIFY_INSTRUCTION + "\nINPUT:\n" + json.dumps(payload, ensure_ascii=False)


def _stage_one(bundle, reviewed, method):
    prompt = _probe_prompt(bundle, reviewed, method)
    schema = _probe_schema(reviewed["groups"])
    client = RecordedClient(bundle["id"], method)
    trace = {"calls": []}
    try:
        data, _ = _request(client, trace, method, prompt, schema)
        return {"id": bundle["id"], "method": method, "status": "success", "results": data,
                "prompt": prompt, "raw_responses": [x["response"]["text"] for x in trace["calls"]],
                "generation_attempts": len(trace["calls"]), "usage": {k: sum(x["response"].get("usage", {}).get(k, 0) for x in trace["calls"]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                "llm_calls": len(trace["calls"])}
    except Exception as exc:
        return {"id": bundle["id"], "method": method, "status": "engineer_failed", "results": {},
                "prompt": prompt, "raw_responses": [x["response"]["text"] for x in trace["calls"]],
                "generation_attempts": len(trace["calls"]), "usage": {k: sum(x["response"].get("usage", {}).get(k, 0) for x in trace["calls"]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                "llm_calls": len(trace["calls"]), "error": f"{type(exc).__name__}: {exc}"}


def _stage_verify(bundle, reviewed, method, probe, forced_keep):
    probe_results = {"status": probe.get("status", "not_run"), "results": probe.get("results", {})}
    prompt = _verify_prompt(bundle, reviewed, method, probe_results, forced_keep)
    schema = _verify_schema(bundle["candidates"], forced_keep)
    client = RecordedClient(bundle["id"], method)
    trace = {"calls": []}
    try:
        data, _ = _request(client, trace, method, prompt, schema)
        return {"id": bundle["id"], "method": method, "status": "success", "actions": data,
                "prompt": prompt, "raw_responses": [x["response"]["text"] for x in trace["calls"]],
                "generation_attempts": len(trace["calls"]), "usage": {k: sum(x["response"].get("usage", {}).get(k, 0) for x in trace["calls"]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                "llm_calls": len(trace["calls"])}
    except Exception as exc:
        return {"id": bundle["id"], "method": method, "status": "engineer_failed", "actions": {},
                "prompt": prompt, "raw_responses": [x["response"]["text"] for x in trace["calls"]],
                "generation_attempts": len(trace["calls"]), "usage": {k: sum(x["response"].get("usage", {}).get(k, 0) for x in trace["calls"]) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                "llm_calls": len(trace["calls"]), "error": f"{type(exc).__name__}: {exc}"}


def _run_smoke_verify():
    transfer.OUT = OUT
    transfer.API_SETTINGS = _settings()
    transfer.RUN_PHASE = "smoke_verify"
    bundles = _bundles()
    scopes = {r["id"]: r for r in read_rows(OUT / "scope.jsonl")}
    decisions = _decisions()
    old_probes = {(r["id"], r["method"]): r for r in read_rows(OUT / "probe_smoke.jsonl")}
    probes, verifies = [], []
    for qid in SMOKE_IDS:
        reviewed = _reviewed_scope(bundles[qid], scopes[qid])
        forced = set(reviewed["unprobeable"])
        d0 = _stage_verify(bundles[qid], reviewed, "d0_verify", {"status": "not_run", "results": {}}, set())
        if reviewed["groups"]:
            for method in ("d1_probe", "d2_probe"):
                item = old_probes.get((qid, method))
                if item is None:
                    item = _stage_one(bundles[qid], reviewed, method)
                probes.append(item)
            d1p, d2p = probes[-2], probes[-1]
        else:
            d1p = d2p = {"status": "not_run", "results": {}}
        d1 = _stage_verify(bundles[qid], reviewed, "d1_verify", d1p, forced if d1p.get("status") != "success" else forced)
        d2 = _stage_verify(bundles[qid], reviewed, "d2_verify", d2p, forced if d2p.get("status") != "success" else forced)
        verifies.extend([d0, d1, d2])
    (OUT / "probe_smoke.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in probes), encoding="utf-8")
    (OUT / "verification_smoke.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verifies), encoding="utf-8")
    print(json.dumps({"phase": "smoke_verify", "probe_records": len(probes), "verification_records": len(verifies),
                      "probe_failures": sum(r["status"] != "success" for r in probes),
                      "verification_failures": sum(r["status"] != "success" for r in verifies)}, ensure_ascii=False))


def _no_scope_row(bundle, method, reason):
    return {"id": bundle["id"], "method": method, "status": "no_approved_scope", "actions": {},
            "reason": reason, "raw_responses": [], "generation_attempts": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, "llm_calls": 0}


def _probe_failed_row(bundle, method, probe):
    return {"id": bundle["id"], "method": method, "status": "probe_failed_preserved", "actions": {},
            "reason": "probe engineering failure; original candidates preserved", "probe_error": probe.get("error"),
            "raw_responses": [], "generation_attempts": 0,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, "llm_calls": 0}


def _read_last(path):
    return {(r["id"], r["method"]): r for r in read_rows(path)} if path.exists() else {}


def _append_rows(path, rows):
    if rows:
        with path.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_full(workers):
    transfer.OUT = OUT
    transfer.API_SETTINGS = _settings()
    transfer.RUN_PHASE = "run"
    bundles = _bundles()
    scopes = {r["id"]: r for r in read_rows(OUT / "scope.jsonl")}
    # Seed current smoke outputs; no smoke request is repeated on resume.
    probes_path, verifies_path = OUT / "probe.jsonl", OUT / "verification.jsonl"
    if not probes_path.exists() and (OUT / "probe_smoke.jsonl").exists():
        probes_path.write_text((OUT / "probe_smoke.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    if not verifies_path.exists() and (OUT / "verification_smoke.jsonl").exists():
        seed = [r for r in read_rows(OUT / "verification_smoke.jsonl")]
        verifies_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in seed), encoding="utf-8")
    reviewed = {i: _reviewed_scope(bundles[i], scopes[i]) for i in IDS}
    approved_ids = {i for i in IDS if reviewed[i]["groups"]}
    probes = _read_last(probes_path)
    verifies = _read_last(verifies_path)
    # Remove pre-decision D1/D2 smoke outputs for no-approved-scope questions
    # from the scored cache; they remain in verification_smoke.jsonl audit.
    verifies = {(i, m): r for (i, m), r in verifies.items()
                if i in approved_ids or m == "d0_verify"}
    _append_rows(verifies_path, [_no_scope_row(bundles[i], m, "no approved scope; original candidates preserved")
                                 for i in IDS if i not in approved_ids for m in ("d1_verify", "d2_verify")])
    for i in IDS:
        if i not in approved_ids:
            verifies[i, "d1_verify"] = _no_scope_row(bundles[i], "d1_verify", "no approved scope; original candidates preserved")
            verifies[i, "d2_verify"] = _no_scope_row(bundles[i], "d2_verify", "no approved scope; original candidates preserved")
    # D0 is the ordinary verification baseline for all questions.
    d0_jobs = [(bundles[i], reviewed[i]) for i in IDS if (i, "d0_verify") not in verifies]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        d0_rows = []
        for row in pool.map(lambda x: _stage_verify(x[0], x[1], "d0_verify", {"status": "not_run", "results": {}}, set()), d0_jobs):
            d0_rows.append(row)
            _append_rows(verifies_path, [row])
    for r in d0_rows:
        verifies[r["id"], "d0_verify"] = r
    # Each approved question gets one D1 and one D2 batch probe.
    probe_jobs = [(bundles[i], reviewed[i], method) for i in approved_ids for method in ("d1_probe", "d2_probe")
                  if (i, method) not in probes]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        probe_rows = []
        for row in pool.map(lambda x: _stage_one(x[0], x[1], x[2]), probe_jobs):
            probe_rows.append(row)
            _append_rows(probes_path, [row])
    for r in probe_rows:
        probes[r["id"], r["method"]] = r
    # Verification consumes probe results but never uses them to add/rewrite answers.
    verify_jobs = []
    for i in approved_ids:
        for method, probe_method in (("d1_verify", "d1_probe"), ("d2_verify", "d2_probe")):
            if (i, method) not in verifies:
                probe = probes.get((i, probe_method), {"status": "engineer_failed", "results": {}})
                forced = set(reviewed[i]["unprobeable"])
                if probe.get("status") != "success":
                    row = _probe_failed_row(bundles[i], method, probe)
                    _append_rows(verifies_path, [row])
                    verifies[i, method] = row
                    continue
                verify_jobs.append((bundles[i], reviewed[i], method, probe, forced))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        verify_rows = []
        for row in pool.map(lambda x: _stage_verify(*x), verify_jobs):
            verify_rows.append(row)
            _append_rows(verifies_path, [row])
    print(json.dumps({"phase": "run", "approved_questions": len(approved_ids), "approved_groups": sum(len(reviewed[i]["groups"]) for i in approved_ids),
                      "d0_new": len(d0_rows), "probe_new": len(probe_rows), "verify_new": len(verify_rows),
                      "probe_failures": sum(r.get("status") != "success" for r in probe_rows),
                      "verify_failures": sum(r.get("status") == "engineer_failed" for r in verify_rows)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "smoke_scope", "scope_review", "write_decisions", "smoke_verify", "run"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        prepare()
    elif args.phase == "write_decisions":
        write_review_decisions()
    elif args.phase == "smoke_verify":
        _run_smoke_verify()
    elif args.phase == "run":
        _run_full(args.workers)
    else:
        run_scope(args.phase, args.workers)


if __name__ == "__main__":
    main()
