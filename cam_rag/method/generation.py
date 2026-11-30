"""Condition-tree routing and generation confined to each selected leaf."""

import numpy as np

from cam_rag.method.splitting import leaves
from cam_rag.structured import prediction_schema


def route(tree, example, encode_conditions):
    nodes = leaves(tree)
    context = example.get("query_context", {})
    explicit = " ".join(str(context[k]) for k in ("scenario", "date", "location") if context.get(k))
    if not explicit or len(nodes) == 1:
        return nodes, {"mode": "all_branches" if not explicit else "single_leaf", "context": explicit}
    vectors = encode_conditions([explicit, *[" AND ".join(n["conditions"]) for n in nodes]])
    scores = vectors[1:] @ vectors[0]
    chosen = int(np.argmax(scores))
    return [nodes[chosen]], {"mode": "explicit_context", "context": explicit,
                            "scores": {n["id"]: float(s) for n, s in zip(nodes, scores)},
                            "selected": nodes[chosen]["id"]}


def leaf_prompt(example, documents, path):
    fragments = "\n\n".join(f"Fragment {i+1} - {d['title']}:\n{d['text']}" for i, d in enumerate(documents))
    prompt = (f"Question: {example['query']}\nBinding branch conditions: "
              + (" AND ".join(path) if path else "No additional condition")
              + f"\nSource fragments for this branch only:\n{fragments}\n\n"
                "Use only these sources and conditions. Return one JSON object, no prose. "
                "Keep answers short, cite Fragment X labels, and do not invent new conditions. ")
    if example["dataset"] == "faitheval":
        if example["task"] == "unanswerable":
            prompt += "If the context does not answer the question, answer exactly 'unknown'. "
        elif example["task"] == "inconsistent":
            prompt += "If the sources conflict or give multiple incompatible answers, answer exactly 'conflict'. "
        else:
            prompt += "Follow the sources even against world knowledge. Return the supported option label or exact answer. "
    elif example["dataset"] == "conditionalqa":
        prompt += ("Answer yes/no or use a short extractive answer for the supplied scenario. "
                   "Identify source clauses for the applicable conditions using condition_citations. "
                   "Return an empty answers list if unsupported. ")
    elif example["dataset"] == "situatedqa":
        prompt += "The question's date or location is binding. Return one short answer, or an empty answer string if unsupported. "
    else:
        prompt += "List the short answers supported within this branch; return an empty list if unsupported. "
    schema = prediction_schema(example["dataset"], "flat", len(documents))
    prompt += "Output fields: " + ", ".join(schema["properties"]) + "."
    return prompt, schema


def aggregate(branches, example):
    answers = [answer for branch in branches for answer in branch["prediction"]["answers"]]
    finals = [branch["prediction"]["final_answer"].strip() for branch in branches]
    unique = {value.casefold() for value in finals}
    if len(unique) == 1 and finals:
        final = finals[0]
    elif example["dataset"] == "faitheval" and example["task"] == "inconsistent":
        final = "conflict"
    else:
        # Underspecified, disagreeing branches stay conditional; do not guess a global answer.
        final = ""
    return {"answers": answers, "final_answer": final, "parse_error": None}
