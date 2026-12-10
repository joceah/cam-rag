"""First-complete-object JSON decoding and schemas for structured requests.

Legacy parse_prediction remains available; runtime callers use the versioned policy below.
No reference answer is consulted, and missing/truncated content is never completed.
"""

import json
import re

from cam_rag.prompts import parse_prediction

PARSER_VERSION = "first-complete-json-object-v2"


def prediction_schema(dataset, method, fragments):
    citation = {"type": "string"}
    if fragments:
        citation["enum"] = [f"Fragment {i+1}" for i in range(fragments)]
    citations = {"type": "array", "items": citation, "maxItems": fragments}
    branch = {"type": "object", "properties": {
        "answer": {"type": "string", "maxLength": 512}, "citations": citations},
        "required": ["answer", "citations"], "additionalProperties": False}
    conditional = method in ("condition_first", "cam_rag") and dataset != "ramdocs"
    if conditional:
        branch["properties"]["condition"] = {"type": "string", "maxLength": 256}
        branch["required"].append("condition")
    if dataset == "conditionalqa":
        branch["properties"]["condition_citations"] = citations
        branch["required"].append("condition_citations")
    properties = {}
    if dataset in ("condambigqa", "conditionalqa", "ramdocs") or conditional:
        key = "conditions" if conditional else "answers"
        properties[key] = {"type": "array", "items": branch,
                           "maxItems": 3 if dataset == "condambigqa" and conditional else 32}
    if dataset not in ("condambigqa", "conditionalqa", "ramdocs"):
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


def first_json_object(text):
    """Ignore prose and trailing data; never complete a malformed JSON value."""
    return next((value for _, _, value in json_blocks(text) if isinstance(value, dict)), None)


def parse_structured(text, documents, dataset, method, finish_reason=None, citation_aliases=None):
    """Use the first complete object, retaining native bare-list/numeric adapters."""
    if finish_reason == "length":
        return parse_prediction(text, documents, finish_reason, citation_aliases), "original"
    data = first_json_object(text)
    strategy = "first_complete_object"
    if data is None:
        try:
            value, _ = json.JSONDecoder().raw_decode(text.lstrip())
        except json.JSONDecodeError:
            return parse_prediction(text, documents, citation_aliases=citation_aliases), "unresolved"
        if (dataset not in ("conditionalqa", "condambigqa") or not isinstance(value, list)
                or any(not isinstance(v, dict) or "conditions" in v or "answers" in v for v in value)):
            return parse_prediction(text, documents, citation_aliases=citation_aliases), "unresolved"
        data = {"conditions" if method in ("condition_first", "cam_rag") else "answers": value}
        strategy = "whole_value_normalization"
    answer = data.get("answer")
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        data["answer"] = str(answer)
    return parse_prediction(json.dumps(data, ensure_ascii=False), documents, citation_aliases=citation_aliases), strategy
