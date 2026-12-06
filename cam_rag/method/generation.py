"""Condition-tree routing and one ordinary-JSON generation call."""

import json

import numpy as np

from cam_rag.baselines.prompts import answer_contract, fragments
from cam_rag.method import PROMPT_VERSIONS
from cam_rag.method.splitting import leaves
from cam_rag.prompts import build_prompt

NATIVE_TASK_DATASETS = ("conditionalqa", "faitheval")
PROMPT_VERSION = PROMPT_VERSIONS["generation"]
CITATION_POLICY = "explicit-evidence-pool-passage-aliases-v1"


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


def select_evidence(nodes, claims, documents, top_k):
    """Reserve each leaf's best passage, then fill one global deduplicated budget."""
    nodes = sorted(nodes, key=lambda node: -node["weight"])[:top_k]
    # Preserve the supplied retrieval score; native pools without one use BGE's score.
    source_scores = {doc["id"]: doc.get("source_score", doc["retrieval_score"]) for doc in documents}
    rankings = []
    for node in nodes:
        scores = {}
        for i in node["indices"]:
            claim = claims[i]
            pid = claim["source_id"]
            scores[pid] = max(scores.get(pid, 0.0), node["claim_weights"][claim["id"]])
        rankings.append(sorted(scores, key=lambda pid: (-scores[pid], -source_scores[pid])))

    candidates = [iter(ranking) for ranking in rankings]
    selected_ids = set()
    # An anchor already selected by another leaf still covers this leaf; do not advance it yet.
    for remaining in candidates:
        pid = next(remaining, None)
        if pid is not None:
            selected_ids.add(pid)
    while len(selected_ids) < top_k:
        previous_count = len(selected_ids)
        for remaining in candidates:
            pid = next((pid for pid in remaining if pid not in selected_ids), None)
            if pid is not None:
                selected_ids.add(pid)
                if len(selected_ids) == top_k:
                    break
        if len(selected_ids) == previous_count:
            break

    branches = []
    for node, ranking in zip(nodes, rankings):
        branches.append({"node_id": node["id"], "conditions": node["conditions"], "weight": node["weight"],
                         "evidence_ids": [pid for pid in ranking if pid in selected_ids],
                         "claims": [{"claim_id": claims[i]["id"], "source_id": claims[i]["source_id"],
                                     "sentence_ids": claims[i]["sentence_ids"],
                                     "support_span": claims[i]["support_span"]} for i in node["indices"]
                                    if claims[i]["source_id"] in selected_ids]})
    return [doc for doc in documents if doc["id"] in selected_ids], branches


def select_unsplit_evidence(claims, weights, documents, top_k):
    """Prioritize legal claim passages, then fill from the original retrieval order."""
    by_id = {doc["id"]: doc for doc in documents}
    scores = {}
    for claim, weight in zip(claims, weights):
        pid = claim["source_id"]
        scores[pid] = max(scores.get(pid, 0.0), float(weight))
    source_scores = {doc["id"]: doc.get("source_score", doc["retrieval_score"]) for doc in documents}
    ranked = sorted(scores, key=lambda pid: (-scores[pid], -source_scores[pid]))
    selected = list(dict.fromkeys([*ranked, *[doc["id"] for doc in documents]]))[:top_k]
    return [by_id[pid] for pid in selected]


def tree_prompt(example, documents, branches, unresolved_noise=None):
    if example["dataset"] == "conditionalqa" and strict_degeneration(branches):
        return build_prompt(example, documents, "flat")
    split = not strict_degeneration(branches)
    if split:
        pool = [{**doc, "title": f"[P{i+1}] {doc['title']}"} for i, doc in enumerate(documents)]
        prompt = ("Evidence pool (each original passage is listed once; [Pi] corresponds to Fragment i):\n"
                  + generation_prompt(example, pool))
    else:
        prompt = generation_prompt(example, documents)
    explicit = binding_context(example)
    scoped_scenario = example["dataset"] == "conditionalqa" and bool(explicit)
    if split:
        if explicit:
            prompt += "\nBinding question context: " + explicit + "\n"
        labels = {doc["id"]: f"[P{i+1}]" for i, doc in enumerate(documents)}
        paths = [{"branch": branch["node_id"], "conditions": branch["conditions"],
                  "passages": [labels[key] for key in branch["evidence_ids"]]} for branch in branches]
        prompt += ("\n\nBranch index (conditions and evidence-pool references):\n"
                   + json.dumps(paths, ensure_ascii=False, indent=2)
                   + "\nUse this branch index to organize the supplied evidence, not as additional factual evidence. ")
        prompt += ("Generate the final response for the supplied scenario using the output format above. "
                   if scoped_scenario else "Generate all answers together using the output format above. ")
        prompt += ("Bind each answer to its branch and listed passages; ignore other scopes in shared passages. "
                   "Every answer must retain ALL explicit question constraints, including nationality, "
                   "role, event and first/last; branch conditions cannot relax them. "
                   "Cite [Pi] evidence using the corresponding Fragment i label in the JSON output. "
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
