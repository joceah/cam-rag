"""Content-preserving JSON recovery and schemas for new structured requests.

Legacy parse_prediction stays unchanged so saved baseline runs remain reproducible.
No reference answer is consulted, and missing/truncated content is never completed.
"""

import json
import re

from cam_rag.prompts import parse_prediction


def prediction_schema(dataset, method, fragments):
    citation = {"type": "string"}
    if fragments:
        citation["enum"] = [f"Fragment {i+1}" for i in range(fragments)]
    citations = {"type": "array", "items": citation, "maxItems": fragments}
    branch = {"type": "object", "properties": {
        "answer": {"type": "string", "maxLength": 512}, "citations": citations},
        "required": ["answer", "citations"], "additionalProperties": False}
    conditional = method in ("condition_first", "cam_rag")
    if conditional:
        branch["properties"]["condition"] = {"type": "string", "maxLength": 256}
        branch["required"].append("condition")
    if dataset == "conditionalqa":
        branch["properties"]["condition_citations"] = citations
        branch["required"].append("condition_citations")
    properties = {}
    if dataset in ("condambigqa", "conditionalqa") or conditional:
        key = "conditions" if conditional else "answers"
        properties[key] = {"type": "array", "items": branch,
                           "maxItems": 3 if dataset == "condambigqa" and conditional else 32}
    if dataset not in ("condambigqa", "conditionalqa"):
        properties["answer"] = {"type": "string", "maxLength": 512}
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def json_blocks(text):
    """Read complete JSON values, skipping nested values of a valid outer value."""
    decoder, cursor = json.JSONDecoder(), 0
    while cursor < len(text):
        match = re.search(r"[\{\[]", text[cursor:])
        if not match:
            return
        start = cursor + match.start()
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        yield start, end, value
        cursor = end


def parse_structured(text, documents, dataset, method, finish_reason=None):
    """Parse only a whole value or an unambiguous final object at the response end."""
    original = parse_prediction(text, documents, finish_reason)
    if not original["parse_error"] or finish_reason == "length":
        return original, "original"

    def normalize(value):
        if isinstance(value, list) and dataset in ("conditionalqa", "condambigqa"):
            if any(not isinstance(v, dict) or "conditions" in v or "answers" in v for v in value):
                return None
            value = {"conditions" if method in ("condition_first", "cam_rag") else "answers": value}
        if not isinstance(value, dict):
            return None
        value = dict(value)
        answer = value.get("answer")
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            value["answer"] = str(answer)
        if dataset in ("faitheval", "situatedqa"):
            if not isinstance(value.get("answer"), str):
                return None
            if method in ("condition_first", "cam_rag") and not isinstance(value.get("conditions"), list):
                return None
        else:
            key = "conditions" if method in ("condition_first", "cam_rag") else "answers"
            if not isinstance(value.get(key), list):
                return None
        parsed = parse_prediction(json.dumps(value, ensure_ascii=False), documents)
        return parsed if not parsed["parse_error"] else None

    try:
        whole = json.loads(text.strip())
    except json.JSONDecodeError:
        whole = None
    normalized = normalize(whole)
    if normalized is not None:
        return normalized, "whole_value_normalization"
    candidates = []
    for start, end, value in json_blocks(text):
        parsed = normalize(value)
        if parsed is not None:
            candidates.append((start, end, parsed))
    tails = [v for v in candidates if not text[v[1]:].strip().strip("`").strip()]
    distinct = {json.dumps(v[2], sort_keys=True) for v in candidates}
    if len(distinct) == 1 and len(tails) == 1:
        return tails[0][2], "unique_final_object_at_end"
    markers = list(re.finditer(
        r"(?im)(?:final\s+(?:task\s+)?answer|the\s+final\s+(?:task\s+)?answer\s+is)\s*[:：]", text))
    if markers:
        final = [v for v in tails if v[0] >= markers[-1].end()]
        if len(final) == 1:
            return final[0][2], "explicit_final_marker"
    return original, "unresolved"
