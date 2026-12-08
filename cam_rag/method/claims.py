"""Query-bound claims grounded by deterministic, passage-local sentence IDs."""

import re
from typing import TypedDict

from jsonschema import ValidationError, validate

from cam_rag.method.conflicts import answer_key

VALIDATION_POLICY = "sentence-id-constraint-per-claim-rejection-v2"
SENTENCE_END = re.compile(r'''[.!?]+["'”’»)\]]*(?=\s|$)''')
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e)\.$", re.I)
INITIALS = re.compile(r"\b(?:[A-Z]\.)+$")

CLAIM_SCHEMA = {"type": "object", "properties": {
    "condition": {"type": "string", "maxLength": 160},
    "answer": {"type": "string", "minLength": 1, "maxLength": 160},
    "statement": {"type": "string", "minLength": 1, "maxLength": 320},
    "sentence_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    "satisfies_all_constraints": {"type": "boolean"},
    "constraint_violation": {"type": "string", "maxLength": 320}},
    "required": ["condition", "answer", "statement", "sentence_ids", "satisfies_all_constraints", "constraint_violation"],
    "additionalProperties": False}


class Claim(TypedDict):
    id: str
    source_id: str
    condition: str
    answer: str
    statement: str
    sentence_ids: list[str]
    support_span: str
    satisfies_all_constraints: bool
    constraint_violation: str
    title: str
    text: str
    retrieval_score: float
    sentence_table: dict[str, str]


def grounded_span(sentence_ids, sentence_table):
    """Recover original text for the generation index, using passage-local IDs."""
    if not sentence_ids or any(sid not in sentence_table for sid in sentence_ids):
        raise ValueError("Evidence sentence IDs must belong to the Claim's passage")
    ids = [sid for sid in sentence_table if sid in sentence_ids]
    return ids, "\n".join(sentence_table[sid] for sid in ids)


def valid_claim(claim):
    """Downstream eligibility follows the restored Gate A and sentence grounding."""
    return (claim.get("satisfies_all_constraints") is True
            and bool(claim.get("sentence_ids")) and bool(claim.get("support_span", "").strip()))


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


def claim_prompt(query, documents, sentence_tables=None):
    if sentence_tables is None:
        sentence_tables = index_sentences(documents)
    fragments = "\n\n".join(
        f"{d['id']} - {d['title']}:\n" + "\n".join(
            f"[{sid}] {sentence}" for sid, sentence in sentence_tables[d["id"]].items())
        for d in documents)
    example_id = next(sid for doc in documents for sid in sentence_tables[doc["id"]])
    return (f"Question: {query}\nRetrieved passages (numbered original sentences):\n{fragments}\n\n"
            "First understand the original question and its explicit constraints. For EACH passage, "
            "identify candidate facts and their applicability conditions in the original text, then jointly "
            "extract condition, answer, statement and supporting sentence IDs using only that text. "
            "condition is a short, concrete prerequisite or scope under which the candidate answers Q; "
            "keep it under 12 words and ground it in the cited sentences. Preserve Q's target entity, "
            "query relation and every explicit qualifier. If no explicit additional condition appears, "
            "use an empty condition; do not invent one or reject an otherwise valid claim. "
            "Do not output reasoning. "
            "HARD CONSTRAINT CHECK: each candidate fact must simultaneously satisfy ALL explicit "
            "question constraints: target entity/work, nationality, identity/role, place, competition/event, "
            "season/version, and time qualifiers including first/last. Titles give context only; cite body sentences. "
            "Set satisfies_all_constraints to the JSON boolean true only when the source supports the candidate "
            "within every binding constraint, and set constraint_violation to an empty string. Otherwise set it "
            "to false and briefly name the violated or unsupported constraint. Different years or sources cannot "
            "excuse a violated constraint. Use no world knowledge. "
            "Give a short complete statement with its source-supported scope. For evidence output ONLY "
            "sentence_ids: one or two IDs from THIS passage. Never copy or rewrite a support_span or quote. "
            "One passage can contain multiple answers under different unspecified conditions; list them separately. "
            "Return an empty list for passages with no candidate answer. Return JSON keyed by the supplied passage IDs. "
            'Each value is a list of {"condition":"...","answer":"...","statement":"...","sentence_ids":["' + example_id + '"],'
            '"satisfies_all_constraints":true,"constraint_violation":""}.')


def claim_batch_schema(documents, max_answers):
    """Check the batch envelope; individual invalid claims are rejected locally."""
    properties = {doc["id"]: {"type": "array", "maxItems": max_answers} for doc in documents}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def claim_schema(documents, max_answers):
    schema = claim_batch_schema(documents, max_answers)
    for spec in schema["properties"].values():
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
        for value in data[doc["id"]]:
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
            # Look up only this passage; unknown/cross-passage IDs cannot supply evidence.
            sentence_ids = [sid for sid in sentences if sid in value["sentence_ids"]]
            reason = None
            if not answer_key(value["answer"]) or not value["statement"].strip():
                reason = "Claim answer and statement must be nonempty"
            elif not sentence_ids:
                reason = "Claim has no valid sentence IDs in its own passage"
            if reason:
                rejected.append({"source_id": doc["id"], "claim": dict(value), "gate": "grounding", "reason": reason})
                continue
            key = (answer_key(value["answer"]), value["condition"].strip().casefold(), tuple(sentence_ids))
            if key in seen:
                continue
            seen.add(key)
            claims.append({**doc, **value, "sentence_ids": sentence_ids,
                           "support_span": "\n".join(sentences[sid] for sid in sentence_ids),
                           "sentence_table": dict(sentences),
                           "id": f"C{offset + len(claims) + 1}", "source_id": doc["id"]})
    return claims, rejected
