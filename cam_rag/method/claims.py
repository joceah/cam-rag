"""Query-bound claim units, retaining their original passages and support spans."""

from typing import TypedDict

from cam_rag.method.conflicts import answer_key


class Claim(TypedDict):
    id: str
    source_id: str
    answer: str
    statement: str
    quote: str
    title: str
    text: str
    retrieval_score: float


def claim_prompt(query, documents):
    fragments = "\n\n".join(f"{d['id']} - {d['title']}:\n{d['text']}" for d in documents)
    return (f"Question: {query}\nRetrieved passages:\n{fragments}\n\n"
            "For EACH passage, extract only short candidate answers to this question. "
            "Keep the question's explicit entity, work, season, role, place and date binding. "
            "For every answer give a short complete statement that includes its text-supported scope, "
            "and a verbatim quote supporting that answer and scope. "
            "One passage can contain multiple answers under different conditions; list them separately. "
            "Return an empty list for passages that do not answer the question. "
            "Use no world knowledge. Return JSON keyed by the supplied passage IDs. "
            'Each value is a list of {"answer":"...","statement":"...","quote":"verbatim source substring"}.')


def claim_schema(documents, max_answers):
    properties = {}
    for doc in documents:
        item = {"type": "object", "properties": {
            "answer": {"type": "string", "minLength": 1, "maxLength": 160},
            "statement": {"type": "string", "minLength": 1, "maxLength": 320},
            "quote": {"type": "string", "minLength": 1, "maxLength": 640}},
            "required": ["answer", "statement", "quote"], "additionalProperties": False}
        properties[doc["id"]] = {"type": "array", "items": item, "maxItems": max_answers}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def materialize_claims(data, documents, offset) -> tuple[list[Claim], list[dict]]:
    claims: list[Claim] = []
    rejected = []
    for doc in documents:
        seen = set()
        source = " ".join((doc["title"] + "\n" + doc["text"]).split())
        for value in data[doc["id"]]:
            quote = " ".join(value["quote"].split())
            reason = None
            if not answer_key(value["answer"]) or not value["statement"].strip():
                reason = "Claim answer and statement must be nonempty"
            elif not quote or quote not in source:
                reason = "Claim quote is not a verbatim source span after whitespace normalization"
            if reason:
                rejected.append({"source_id": doc["id"], "claim": dict(value), "reason": reason})
                continue
            key = (answer_key(value["answer"]), quote)
            if key in seen:
                continue
            seen.add(key)
            claims.append({**doc, **value, "quote": quote,
                           "id": f"C{offset + len(claims) + 1}", "source_id": doc["id"]})
    return claims, rejected
