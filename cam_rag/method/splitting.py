"""Claim-level condition trees with two-part Shannon description lengths in bits."""

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from cam_rag.method.claims import scope_key, valid_claim

SPLIT_POLICY = "condition-grounded-anchors-parent-coded-residual-v2"
MIN_ASSIGNMENT_SIMILARITY = 0.5


@dataclass
class SplitProposal:
    anchors: tuple
    conditions: tuple
    vectors: np.ndarray
    supports: tuple = ()


def conditional_proposals(attributions, active, encode_conditions):
    """Merge pairwise-compatible Conditional clusters into maximal 2–4-way proposals."""
    active = set(active)
    conditions, supports, edges, inconsistent = {}, {}, set(), set()
    for item in attributions:
        if (not item["is_conflict"] or item["relation"] != "Conditional"
                or not set(item["pair"]).issubset(active)):
            continue
        a, b = item["pair"]
        for side, index in (("a", a), ("b", b)):
            support = item[f"scope_{side}"]
            if index in supports and (supports[index] != support or conditions[index] != item[f"condition_{side}"]):
                inconsistent.add(index)
            conditions[index], supports[index] = item[f"condition_{side}"], support
        edges.add(frozenset((a, b)))
    groups = [group for size in range(2, min(4, len(conditions)) + 1)
              for group in combinations(conditions, size)
              if not set(group) & inconsistent
              and len({scope_key(supports[i])[0] for i in group}) == 1
              and len({scope_key(supports[i])[1] for i in group}) == size
              and all(frozenset(pair) in edges for pair in combinations(group, 2))]
    # Preserve the existing maximal-clique proposal policy; every candidate now pays for residuals.
    maximal = [group for group in groups
               if not any(set(group) < set(other) for other in groups)]
    return [SplitProposal(group, tuple(conditions[i] for i in group),
                          encode_conditions([f"{supports[i]['dimension']}: {supports[i]['value']}" for i in group]),
                          tuple(supports[i] for i in group)) for group in maximal]


def shannon_data_bits(indices, weights, labels):
    """L(D_m | m) = W(m) H(p_m), with the empty node contributing zero bits."""
    masses = {}
    for i in indices:
        masses[labels[i]] = masses.get(labels[i], 0.0) + float(weights[i])
    total = math.fsum(masses.values())
    return math.fsum(mass * math.log2(total / mass) for mass in masses.values() if mass > 0)


def split_weights(weights, groups):
    """Children inherit weights without renormalizing; residuals stay at their parent."""
    result = []
    for indices in groups:
        target = np.zeros_like(weights)
        target[indices] = weights[indices]
        result.append(target)
    return result


def mdl_gain(parent, groups, conditions, weights, labels, penalty):
    assigned = [i for group in groups for i in group]
    assigned_set = set(assigned)
    if len(assigned) != len(assigned_set) or not assigned_set.issubset(parent):
        raise ValueError("Child assignments must be disjoint subsets of the parent")
    residual = [i for i in parent if i not in assigned_set]
    child_weights = split_weights(weights, groups)
    parent_bits = shannon_data_bits(parent, weights, labels)
    child_bits = [shannon_data_bits(indices, local, labels)
                  for indices, local in zip(groups, child_weights)]
    # A deterministic Unicode word/punctuation tokenizer defines |tokens(c)|.
    length = sum(len(re.findall(r"\w+|[^\w\s]", c)) for c in conditions)
    model_bits = math.log2(1 + length) + len(groups) - 1
    masses = {}
    for i in parent:
        masses[labels[i]] = masses.get(labels[i], 0.0) + float(weights[i])
    parent_weight = math.fsum(masses.values())
    residual_bits = math.fsum(float(weights[i]) * math.log2(parent_weight / masses[labels[i]])
                              for i in residual if weights[i] > 0)
    residual_weight = math.fsum(float(weights[i]) for i in residual)
    reduction = parent_bits - math.fsum(child_bits) - residual_bits
    return {"gain": reduction - penalty * model_bits, "data_gain_bits": reduction,
            "parent_data_bits": parent_bits, "child_data_bits": child_bits,
            "model_bits": model_bits, "penalty_bits": penalty * model_bits,
            "parent_weight": parent_weight, "residual_indices": residual,
            "residual_weight": residual_weight, "residual_data_bits": residual_bits,
            "coverage": 1 - residual_weight / parent_weight if parent_weight else 0.0,
            "child_weights": [float(local.sum()) for local in child_weights],
            "condition_tokens": length}


def build_tree(active, proposals, vectors, weights, labels, config, claims):
    # Gate C: only sentence-grounded claims that passed Q's constraints may be assigned.
    active = [i for i in active if valid_claim(claims[i])]

    def grow(indices, path, path_scopes, path_support, anchor, depth, name, local_weights):
        bits = shannon_data_bits(indices, local_weights, labels)
        node = {"id": name, "indices": list(indices), "conditions": list(path),
                "claim_ids": [claims[i]["id"] for i in indices],
                "claim_weights": {claims[i]["id"]: float(local_weights[i]) for i in indices},
                # Derive membership solely from claims; never retrieve passages by path words.
                "evidence_ids": list(dict.fromkeys(claims[i]["source_id"] for i in indices)),
                "weight": float(local_weights[indices].sum()), "data_bits": bits,
                "condition_scopes": list(path_scopes), "path_support": path_support, "anchor_index": anchor,
                "residual_indices": [], "residual_weight": 0.0,
                "children": [], "candidate_splits": []}
        if len(indices) < 2 or bits == 0 or depth >= config.max_depth:
            node["stop_reason"] = ("singleton_or_empty" if len(indices) < 2 else
                                   "answer_consensus" if bits == 0 else "max_depth")
            return node
        choices = []
        for proposal in proposals:
            if not set(proposal.anchors).issubset(indices):
                continue
            if not 2 <= len(proposal.anchors) <= 4 or len(proposal.conditions) != len(proposal.anchors):
                raise ValueError("A split needs 2–4 anchors and one condition per anchor")
            if len({labels[i] for i in proposal.anchors}) != len(proposal.anchors):
                raise ValueError("Split anchors must belong to distinct answer clusters")
            if (len(proposal.supports) != len(proposal.anchors)
                    or any(s["claim_id"] != claims[i]["id"] or s["source_id"] != claims[i]["source_id"]
                           for i, s in zip(proposal.anchors, proposal.supports))):
                continue  # No Gate B certificate: no fixed anchor assignment.
            dimension = scope_key(proposal.supports[0])[0]
            if (any(scope_key(s)[0] != dimension for s in proposal.supports)
                    or len({scope_key(s)[1] for s in proposal.supports}) != len(proposal.anchors)
                    or dimension in {scope_key(s)[0] for s in path_scopes}):
                continue
            anchor_sides = {i: side for side, i in enumerate(proposal.anchors)}
            scores = vectors[indices] @ proposal.vectors.T
            groups = [[] for _ in proposal.anchors]
            assignments = {}
            for i, similarities in zip(indices, scores):
                if i in anchor_sides:
                    side = anchor_sides[i]
                    groups[side].append(i)
                    assignments[i] = proposal.supports[side]
                    continue
                # Semantic similarity is only a filter. A grounded canonical scope match is also required.
                matches = [(side, scope) for side, condition in enumerate(proposal.supports)
                           for scope in claims[i]["local_scope"] if scope_key(scope) == scope_key(condition)]
                if len({side for side, _ in matches}) != 1:
                    continue
                ranked = np.argsort(-similarities, kind="stable")
                best, second = similarities[ranked[0]], similarities[ranked[1]]
                if (best >= MIN_ASSIGNMENT_SIMILARITY
                        and best - second >= config.soft_assignment_margin and ranked[0] == matches[0][0]):
                    side, scope = matches[0]
                    groups[side].append(i)
                    assignments[i] = {**scope, "source_id": claims[i]["source_id"], "claim_id": claims[i]["id"]}
            values = mdl_gain(indices, groups, proposal.conditions, local_weights, labels, config.mdl_lambda)
            record = {**values, "anchors": list(proposal.anchors), "arity": len(groups),
                      "conditions": list(proposal.conditions), "child_indices": groups,
                      "condition_scopes": [{"dimension": s["dimension"], "value": s["value"]}
                                           for s in proposal.supports]}
            node["candidate_splits"].append(record)
            choices.append((record, proposal, assignments))
        if not choices:
            node["stop_reason"] = "no_conditional_proposal"
            return node
        record, proposal, assignments = max(choices, key=lambda x: x[0]["gain"])
        if record["gain"] <= 0:
            node["stop_reason"] = "no_positive_mdl_gain"
            return node
        node["accepted_split"] = record
        node["residual_indices"] = record["residual_indices"]
        node["residual_weight"] = record["residual_weight"]
        child_weights = split_weights(local_weights, record["child_indices"])
        for side, group in enumerate(record["child_indices"]):
            child_support = {claims[i]["id"]: [*path_support[claims[i]["id"]], assignments[i]] for i in group}
            node["children"].append(grow(group, (*path, proposal.conditions[side]),
                                         (*path_scopes, record["condition_scopes"][side]), child_support,
                                         proposal.anchors[side], depth + 1,
                                         f"{name}.{side}", child_weights[side]))
        return node
    return grow(list(active), (), (), {claims[i]["id"]: [] for i in active}, None, 0, "root", weights)


def leaves(node):
    if not node["children"]:
        return [node]
    return [leaf for child in node["children"] for leaf in leaves(child)]


def residual_nodes(node):
    return ([node] if node["residual_indices"] else []) + [
        residual for child in node["children"] for residual in residual_nodes(child)]
