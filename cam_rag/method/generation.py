"""Condition-tree routing and one ordinary-JSON generation call."""

import json

import numpy as np

from cam_rag.method.splitting import leaves
from cam_rag.prompts import build_prompt


def binding_context(example):
    context = example.get("query_context", {})
    return " ".join(str(context[k]) for k in ("scenario", "date", "location") if context.get(k))


def strict_degeneration(nodes):
    # Pass the full tree's leaves, not the routed subset. The unsplit root has no path.
    return len(nodes) == 1 and not nodes[0]["conditions"]


def route(tree, example, encode_conditions):
    nodes = leaves(tree)
    explicit = binding_context(example)
    if not explicit or len(nodes) == 1:
        return nodes, {"mode": "all_branches" if not explicit else "single_leaf", "context": explicit}
    vectors = encode_conditions([explicit, *[" AND ".join(n["conditions"]) for n in nodes]])
    scores = vectors[1:] @ vectors[0]
    chosen = int(np.argmax(scores))
    return [nodes[chosen]], {"mode": "explicit_context", "context": explicit,
                            "scores": {n["id"]: float(s) for n, s in zip(nodes, scores)},
                            "selected": nodes[chosen]["id"]}


def tree_prompt(example, documents, branches):
    prompt = build_prompt(example, documents, "condition_first")
    if strict_degeneration(branches):
        return prompt
    explicit = binding_context(example)
    if explicit:
        prompt += "\nBinding question context: " + explicit + "\n"
    labels = {doc["id"]: f"Fragment {i+1}" for i, doc in enumerate(documents)}
    paths = [{"branch": branch["node_id"], "conditions": branch["conditions"],
              "fragments": [labels[key] for key in branch["evidence_ids"]],
              "support_spans": [{"fragment": labels[c["source_id"]], "quote": c["quote"]}
                                for c in branch["claims"]]} for branch in branches]
    return (prompt + "\n\nCondition tree (paths and assigned fragments):\n"
            + json.dumps(paths, ensure_ascii=False, indent=2)
            + "\nUse this tree to organize the supplied evidence, not as additional factual evidence. "
              "Generate all answers together using the output format above. "
              "Bind each answer to its path and supporting spans; ignore other scopes in shared passages. "
              "Merge paths that describe the same interpretation or jointly answer the question. "
              "Do not force one answer per path or copy unsupported conditions. "
              "Cover all source-supported interpretations relevant to the original question.\n")
