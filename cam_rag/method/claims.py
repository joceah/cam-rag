"""Query-bound claims grounded by deterministic, passage-local sentence IDs."""

import re
from typing import TypedDict

from jsonschema import ValidationError, validate

from cam_rag.method.conflicts import answer_key

VALIDATION_POLICY = "query-frame-local-scope-in-call-semantic-gate-v3"
SENTENCE_END = re.compile(r'''[.!?]+["'”’»)\]]*(?=\s|$)''')
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e)\.$", re.I)
INITIALS = re.compile(r"\b(?:[A-Z]\.)+$")

SCOPE_SCHEMA = {"type": "object", "properties": {
    "dimension": {"type": "string", "minLength": 1, "maxLength": 80},
    "value": {"type": "string", "minLength": 1, "maxLength": 160},
    "sentence_ids": {"type": "array", "items": {"type": "string"},
                     "minItems": 1, "maxItems": 2, "uniqueItems": True}},
    "required": ["dimension", "value", "sentence_ids"], "additionalProperties": False}

QUERY_SCHEMA = {"type": "object", "properties": {
    "target_entity": {"type": "string", "minLength": 1},
    "query_relation": {"type": "string", "minLength": 1},
    "explicit_constraints": {"type": "array", "items": {
        "type": "object", "properties": {"dimension": {"type": "string", "minLength": 1},
                                          "value": {"type": "string", "minLength": 1}},
        "required": ["dimension", "value"], "additionalProperties": False}},
    "unspecified_dimensions": {"type": "array", "items": {"type": "string", "minLength": 1},
                               "uniqueItems": True}},
    "required": ["target_entity", "query_relation", "explicit_constraints", "unspecified_dimensions"],
    "additionalProperties": False}

CLAIM_SCHEMA = {"type": "object", "properties": {
    "answer": {"type": "string", "minLength": 1, "maxLength": 160},
    "statement": {"type": "string", "minLength": 1, "maxLength": 320},
    "sentence_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    "satisfies_all_constraints": {"type": "boolean"},
    "constraint_violation": {"type": "string", "maxLength": 320},
    "validation_status": {"type": "string", "enum": ["valid", "invalid", "uncertain"]},
    "validation_reason": {"type": "string", "maxLength": 160},
    "local_scope": {"type": "array", "items": SCOPE_SCHEMA}},
    "required": ["answer", "statement", "sentence_ids", "satisfies_all_constraints", "constraint_violation",
                 "validation_status", "validation_reason", "local_scope"],
    "additionalProperties": False}


class Claim(TypedDict):
    id: str
    source_id: str
    answer: str
    statement: str
    sentence_ids: list[str]
    support_span: str
    satisfies_all_constraints: bool
    constraint_violation: str
    validation_status: str
    validation_reason: str
    query_frame: dict
    local_scope: list[dict]
    sentence_table: dict[str, str]
    title: str
    text: str
    retrieval_score: float


def split_sentences(text):
    """Slice original text without rewriting quotes, punctuation or inner whitespace."""
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(text):
        prefix = text[:match.start() + 1]
        if text[match.start()] == "." and (ABBREVIATION.search(prefix) or INITIALS.search(prefix)):
            continue
        sentence = text[start:match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def index_sentences(documents):
    """Assign IDs once over the full Top-M pool, before dividing it into batches."""
    return {doc["id"]: {f"P{p}-S{s}": sentence
                        for s, sentence in enumerate(split_sentences(doc["text"]), 1)}
            for p, doc in enumerate(documents, 1)}


def grounded_span(sentence_ids, sentences):
    """Reject the whole reference if even one ID is unknown or belongs to another passage."""
    if not sentence_ids or any(sid not in sentences for sid in sentence_ids):
        raise ValueError("Every sentence ID must belong to the claim's own passage")
    ordered = [sid for sid in sentences if sid in sentence_ids]
    return ordered, "\n".join(sentences[sid] for sid in ordered)


def scope_key(scope):
    return answer_key(scope["dimension"]), answer_key(scope["value"])


def valid_claim(claim):
    return (claim.get("satisfies_all_constraints") is True
            and claim.get("validation_status") == "valid"
            and not claim.get("constraint_violation")
            and bool(claim.get("sentence_ids")) and bool(claim.get("support_span")))


def claim_prompt(query, documents, sentence_tables=None):
    if sentence_tables is None:
        sentence_tables = index_sentences(documents)
    fragments = "\n\n".join(
        f"{d['id']} - {d['title']}:\n" + "\n".join(
            f"[{sid}] {sentence}" for sid, sentence in sentence_tables[d["id"]].items())
        for d in documents)
    example_id = next(sid for doc in documents for sid in sentence_tables[doc["id"]])
    return (f"Question: {query}\nRetrieved passages (numbered original sentences):\n{fragments}\n\n"
            "In this SAME extraction response, first represent the ORIGINAL question as query_frame: "
            "target_entity (E), query_relation (R, including the requested answer type), "
            "explicit_constraints (B: dimension/value bindings actually stated in Q), and "
            "unspecified_dimensions (U: dimensions Q leaves open, discovered from these passages). "
            "Do not invent fixed constraints or use outside knowledge. Entity referents can only be "
            "instantiated when Q leaves them ambiguous. Preserve the direction of R: entering and leaving, "
            "starting and ending are different relations. Resolve first/last within Q's exact target and event scope. "
            "For EACH passage, extract short candidate answers to this question using only its text. "
            "HARD CONSTRAINT CHECK: each candidate fact must simultaneously satisfy ALL explicit "
            "question constraints: target entity/work, nationality, identity/role, place, competition/event, "
            "season/version, and time qualifiers including first/last. Titles give context only; cite body sentences. "
            "Set satisfies_all_constraints to the JSON boolean true only when the source supports the candidate "
            "within every binding constraint, and set constraint_violation to an empty string. Otherwise set it "
            "to false and briefly name the violated or unsupported constraint. Different years or sources cannot "
            "excuse a violated constraint. Use no world knowledge. "
            "Before emitting each Claim, recheck Q and the ORIGINAL sentences, rather than trusting your "
            "candidate statement: do they entail the answer AND statement, answer R for E, and satisfy every B? "
            "Set validation_status to valid only if all checks pass, invalid if contradicted or irrelevant, "
            "uncertain if evidence cannot establish them. Give validation_reason in at most eight words. "
            "A true satisfies_all_constraints flag alone is insufficient. No separate verification request follows. "
            "Give a short complete statement with its source-supported scope. For evidence output ONLY "
            "sentence_ids: one or two IDs from THIS passage. Never copy or rewrite a support_span or quote. "
            "Add local_scope as a list of {dimension,value,sentence_ids} for the scope of THIS Claim, "
            "supported by its passage's body sentences. Use concise canonical dimension/value names; "
            "synonymous expressions must share a value. Do not copy unrelated scope words from a passage "
            "containing multiple facts. Leave local_scope empty if no scope is established; never infer it "
            "from the answer or require every Claim to have a condition. "
            "One passage can contain multiple answers under different unspecified conditions; list them separately. "
            "Return an empty list for passages with no candidate answer. Return one object with query_frame "
            "and claims, where claims is keyed by the supplied passage IDs. "
            'Each passage value is a list of {"answer":"...","statement":"...","sentence_ids":["' + example_id + '"],'
            '"satisfies_all_constraints":true,"constraint_violation":"","validation_status":"valid",'
            '"validation_reason":"Original sentences support the requested fact","local_scope":[]}.')


def claim_batch_schema(documents, max_answers):
    """Check the batch envelope; individual invalid claims are rejected locally."""
    properties = {doc["id"]: {"type": "array", "maxItems": max_answers} for doc in documents}
    return {"type": "object", "properties": {"query_frame": QUERY_SCHEMA, "claims": {
        "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}},
        "required": ["query_frame", "claims"], "additionalProperties": False}


def claim_schema(documents, max_answers):
    schema = claim_batch_schema(documents, max_answers)
    for spec in schema["properties"]["claims"]["properties"].values():
        spec["items"] = CLAIM_SCHEMA
    return schema


def materialize_claims(data, documents, offset, sentence_tables=None) -> tuple[list[Claim], list[dict]]:
    if sentence_tables is None:
        sentence_tables = index_sentences(documents)
    claims: list[Claim] = []
    rejected = []
    for doc in documents:
        seen = set()
        sentences = sentence_tables[doc["id"]]
        for value in data["claims"][doc["id"]]:
            if (not isinstance(value, dict) or type(value.get("satisfies_all_constraints")) is not bool
                    or not isinstance(value.get("constraint_violation"), str)):
                rejected.append({"source_id": doc["id"], "claim": value, "gate": "A",
                                 "reason": "Missing or invalid constraint check fields"})
                continue
            if not value["satisfies_all_constraints"]:
                rejected.append({"source_id": doc["id"], "claim": dict(value), "gate": "A",
                                 "reason": value["constraint_violation"] or "Candidate fails explicit question constraints"})
                continue
            try:
                validate(value, CLAIM_SCHEMA)
            except ValidationError as error:
                rejected.append({"source_id": doc["id"], "claim": value,
                                 "gate": "claim_schema", "reason": error.message})
                continue
            if value["validation_status"] != "valid" or value["constraint_violation"].strip():
                rejected.append({"source_id": doc["id"], "claim": dict(value), "gate": "A",
                                 "reason": value["validation_reason"] or value["constraint_violation"]
                                           or "Candidate has not passed the in-call semantic check"})
                continue
            # Look up only this passage; unknown/cross-passage IDs cannot supply evidence.
            try:
                sentence_ids, support_span = grounded_span(value["sentence_ids"], sentences)
                scopes = []
                for scope in value["local_scope"]:
                    ids, span = grounded_span(scope["sentence_ids"], sentences)
                    if not all(scope_key(scope)):
                        raise ValueError("Scope dimension and value must be nonempty")
                    scopes.append({**scope, "sentence_ids": ids, "support_span": span})
                if not answer_key(value["answer"]) or not value["statement"].strip():
                    raise ValueError("Claim answer and statement must be nonempty")
            except ValueError as error:
                rejected.append({"source_id": doc["id"], "claim": dict(value), "gate": "grounding", "reason": str(error)})
                continue
            key = (answer_key(value["answer"]), tuple(sentence_ids), tuple(scope_key(s) for s in scopes))
            if key in seen:
                continue
            seen.add(key)
            claims.append({**doc, **value, "sentence_ids": sentence_ids,
                           "support_span": support_span, "local_scope": scopes, "query_frame": data["query_frame"],
                           "sentence_table": sentences,
                           "id": f"C{offset + len(claims) + 1}", "source_id": doc["id"]})
    return claims, rejected
