"""Condition-tree routing and one ordinary-JSON generation call."""

import json

import numpy as np

from cam_rag.baselines.prompts import answer_contract, fragments
from cam_rag.method.splitting import leaves
from cam_rag.prompts import build_prompt

NATIVE_TASK_DATASETS = ("conditionalqa", "faitheval")
PROMPT_VERSION = "soft-routing-topk-flat-degeneration-v5"


def generation_prompt(example, documents):
    if example["dataset"] not in NATIVE_TASK_DATASETS:
        return build_prompt(example, documents, "condition_first")
    prompt = (f"Question: {example['query']}\nRetrieved fragments:\n{fragments(documents)}\n\n"
              "Use only the supplied fragments. Return one JSON object only. "
              "Cite sources using original Fragment X labels.\n")
    if example["dataset"] == "conditionalqa":
        prompt += ('First field: "reasoning": "one or two concise sentences checking the supplied '
                   'scenario against the relevant evidence". Write this field before "answers". '
                   'Put the explanation in reasoning; keep each answer to yes/no or a short source extract.\n')
    return prompt + answer_contract(example)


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
    ranked = np.argsort(-scores, kind="stable")
    gap = float(scores[ranked[0]] - scores[ranked[1]])
    routing = {"context": explicit, "scores": {n["id"]: float(s) for n, s in zip(nodes, scores)},
               "score_gap": gap}
    if gap < 0.05:
        ordered = [nodes[i] for i in ranked]
        return ordered, {**routing, "mode": "soft_all_branches", "selected": [n["id"] for n in ordered]}
    chosen = nodes[ranked[0]]
    return [chosen], {**routing, "mode": "explicit_context", "selected": chosen["id"]}


def tree_prompt(example, documents, branches, unresolved_noise=None):
    if example["dataset"] == "conditionalqa" and strict_degeneration(branches):
        return build_prompt(example, documents, "flat")
    prompt = generation_prompt(example, documents)
    explicit = binding_context(example)
    scoped_scenario = example["dataset"] == "conditionalqa" and bool(explicit)
    if not strict_degeneration(branches):
        if explicit:
            prompt += "\nBinding question context: " + explicit + "\n"
        labels = {doc["id"]: f"Fragment {i+1}" for i, doc in enumerate(documents)}
        paths = [{"branch": branch["node_id"], "conditions": branch["conditions"],
                  "fragments": [labels[key] for key in branch["evidence_ids"]],
                  "support_spans": [{"fragment": labels[c["source_id"]], "quote": c["quote"]}
                                    for c in branch["claims"]]} for branch in branches]
        prompt += ("\n\nCondition tree (paths and assigned fragments):\n"
                   + json.dumps(paths, ensure_ascii=False, indent=2)
                   + "\nUse this tree to organize the supplied evidence, not as additional factual evidence. ")
        prompt += ("Generate the final response for the supplied scenario using the output format above. "
                   if scoped_scenario else "Generate all answers together using the output format above. ")
        prompt += ("Bind each answer to supporting spans. Tree paths are structured highlights, not an exhaustive "
                   "restriction on relevant evidence; consider all supplied fragments, including those outside the paths. "
                   "Merge paths that describe the same interpretation or jointly answer the question. "
                   "Do not force one answer per path or copy unsupported conditions.\n")
        if not scoped_scenario:
            prompt += "Cover all source-supported interpretations relevant to the original question.\n"
        if example["dataset"] == "conditionalqa":
            prompt += ("Keep each answer to yes/no or a short source extract. Use condition_citations for "
                       "original condition clauses; do not replace the answers field with a conditions essay.\n")
        elif example["dataset"] == "faitheval" and example["task"] == "inconsistent":
            prompt += ("Tree paths do not override the task rule. If the context contains conflicting "
                       "information or multiple answers, return {\"answer\":\"conflict\"}.\n")
    if scoped_scenario:
        prompt += ("\nThe question specifies a concrete scenario. Output only the final answers applicable "
                   "to that scenario, using the supplied tree paths to interpret evidence scopes. Do not list inapplicable "
                   "branches or other cases mentioned in shared source passages. Do not add separate answers "
                   "for background facts or intermediate steps.\n")
    if unresolved_noise:
        prompt += ("\n\nUnresolved evidence conflicts detected by CAM-RAG:\n"
                   + json.dumps(unresolved_noise, ensure_ascii=False, indent=2)
                   + "\nThese answer clusters remain in conflict after arbitration. Treat this as a conflict "
                     "signal when applying the task rule; do not silently choose one side or invent a "
                     "condition to reconcile them. Keep the output format above.\n")
        if example["dataset"] == "faitheval" and example["task"] == "inconsistent":
            prompt += 'For this inconsistent-context task, the exact final answer for unresolved conflicting answers is "conflict".\n'
    return prompt
