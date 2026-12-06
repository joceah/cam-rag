"""Condition-tree routing and one ordinary-JSON generation call."""

import json

import numpy as np

from cam_rag.baselines.prompts import answer_contract, fragments
from cam_rag.method import PROMPT_VERSIONS
from cam_rag.method.claims import grounded_span, scope_key, split_sentences, valid_claim
from cam_rag.method.splitting import leaves
from cam_rag.prompts import build_prompt

NATIVE_TASK_DATASETS = ("conditionalqa", "faitheval")
PROMPT_VERSION = PROMPT_VERSIONS["generation"]
CITATION_POLICY = "grounded-claim-path-index-selected-passage-aliases-v2"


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


def select_evidence(nodes, claims, documents, top_k, residual_nodes=(), selection_trace=None):
    """Reserve complete-path anchors, then rank legal leaf/residual evidence in one budget."""
    nodes = sorted(nodes, key=lambda node: -node["weight"])
    # Preserve the supplied retrieval score; native pools without one use BGE's score.
    source_scores = {doc["id"]: doc.get("source_score", doc["retrieval_score"]) for doc in documents}
    by_id = {doc["id"]: doc for doc in documents}
    selected_ids, covered, uncovered = set(), [], []

    def complete_path(node, index):
        support = node["path_support"].get(claims[index]["id"], [])
        return (valid_claim(claims[index]) and len(support) == len(node["conditions"])
                and [scope_key(s) for s in support] == [scope_key(s) for s in node["condition_scopes"]])

    for node in nodes:
        anchor = node["anchor_index"]
        if anchor not in node["indices"] or not complete_path(node, anchor):
            uncovered.append({"node_id": node["id"], "reason": "no_complete_path_anchor"})
            continue
        required = {claims[anchor]["source_id"],
                    *[s["source_id"] for s in node["path_support"][claims[anchor]["id"]]]}
        if not required.issubset(by_id) or len(selected_ids | required) > top_k:
            uncovered.append({"node_id": node["id"], "reason": "anchor_evidence_exceeds_budget"})
            continue
        selected_ids.update(required)
        covered.append(node)

    candidate_ids = {claims[i]["source_id"] for node in covered for i in node["indices"]
                     if complete_path(node, i)}
    candidate_ids.update(claims[i]["source_id"] for node in residual_nodes for i in node["residual_indices"]
                         if valid_claim(claims[i]))
    # Existing source/retrieval scores remain the only ranking rule; stable ties use retrieval order.
    remaining = sorted((doc["id"] for doc in documents if doc["id"] in candidate_ids - selected_ids),
                       key=lambda pid: -source_scores[pid])
    selected_ids.update(remaining[:max(0, top_k - len(selected_ids))])

    def reference(claim, sentence_ids):
        ids, span = grounded_span(sentence_ids, claim["sentence_table"])
        original = split_sentences(by_id[claim["source_id"]]["text"])
        if any(claim["sentence_table"][sid] not in original for sid in ids):
            raise ValueError("Claim index must cite the actual supplied original sentences")
        return {"source_id": claim["source_id"], "sentence_ids": ids, "support_span": span}

    def entry(index, support):
        claim = claims[index]
        condition_support = []
        for scope in support:
            if scope["claim_id"] != claim["id"] or scope["source_id"] != claim["source_id"]:
                raise ValueError("Path support must belong to its verified Claim")
            condition_support.append({"dimension": scope["dimension"], "value": scope["value"],
                                      **reference(claim, scope["sentence_ids"])})
        return {"claim_id": claim["id"], "candidate_answer": claim["answer"],
                **reference(claim, claim["sentence_ids"]), "condition_support": condition_support}

    branches = []
    for node in covered:
        entries = [entry(i, node["path_support"][claims[i]["id"]]) for i in node["indices"]
                   if claims[i]["source_id"] in selected_ids and complete_path(node, i)]
        branches.append({"node_id": node["id"], "conditions": node["conditions"], "weight": node["weight"],
                         "anchor_claim_id": claims[node["anchor_index"]]["id"],
                         "evidence_ids": list(dict.fromkeys(e["source_id"] for e in entries)), "claims": entries})
    residual_index = []
    for node in residual_nodes:
        entries = [entry(i, node["path_support"][claims[i]["id"]]) for i in node["residual_indices"]
                   if claims[i]["source_id"] in selected_ids and valid_claim(claims[i])]
        if entries:
            residual_index.append({"node_id": node["id"], "conditions": node["conditions"], "claims": entries})
    if selection_trace is not None:
        selection_trace.update(uncovered_branches=uncovered, residual_claims=residual_index)
    return [doc for doc in documents if doc["id"] in selected_ids], branches


def tree_prompt(example, documents, branches, unresolved_noise=None, residual_claims=()):
    if strict_degeneration(branches):
        return build_prompt(example, documents, "condition_first")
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
        def indexed_claim(claim):
            def citation(ref):
                return {"passage": labels[ref["source_id"]], "sentence_ids": ref["sentence_ids"],
                        "support_span": ref["support_span"]}
            return {"claim_id": claim["claim_id"], "candidate_answer": claim["candidate_answer"],
                    **citation(claim), "condition_support": [
                        {"dimension": s["dimension"], "value": s["value"], **citation(s)}
                        for s in claim["condition_support"]]}

        paths = [{"branch": branch["node_id"], "conditions": branch["conditions"],
                  "claims": [indexed_claim(c) for c in branch["claims"]]} for branch in branches]
        prompt += ("\n\nClaim index (conditions, candidate answers and original supporting sentences):\n"
                   + json.dumps(paths, ensure_ascii=False, indent=2)
                   + "\nUse this Claim index only to organize the supplied original passages. "
                   "Candidate answers, extracted scopes and tree conditions are model-produced hints, "
                   "not independent facts. Verify each against the original passages and the question. "
                   "Sentence IDs identify original source sentences; they are not passage citation aliases. ")
        if residual_claims:
            residual_index = [{"node": item["node_id"], "established_conditions": item["conditions"],
                               "claims": [indexed_claim(c) for c in item["claims"]]} for item in residual_claims]
            prompt += ("\nResidual Claim index (unassigned evidence; no additional condition inferred):\n"
                       + json.dumps(residual_index, ensure_ascii=False, indent=2)
                       + "\nThese valid candidates lack a unique branch assignment. Consider their original "
                       "evidence without inventing a condition or discarding them for being unassigned. ")
        prompt += ("Generate the final response for the supplied scenario using the output format above. "
                   if scoped_scenario else "Generate all answers together using the output format above. ")
        prompt += ("Bind every answer and condition to its actual supporting sentences in the supplied passages; "
                   "ignore other scopes in shared passages. All citations must reference the actual evidence pool. "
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
                   + "\nThis is an organizational signal, not independent factual evidence. Verify the "
                     "candidate conflict against the supplied original passages when applying the task rule; "
                     "do not silently choose one side of a supported conflict or invent a condition to "
                     "reconcile it. Keep the output format above.\n")
        if example["dataset"] == "faitheval" and example["task"] == "inconsistent":
            prompt += 'For this inconsistent-context task, return "conflict" when the supplied original context supports conflicting answers.\n'
    return prompt
