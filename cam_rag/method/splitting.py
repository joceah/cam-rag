"""Claim-level condition trees with two-part Shannon description lengths in bits."""

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

SPLIT_POLICY = "k-way-anchor-clusters-confident-exclusive-v1"
MIN_ASSIGNMENT_SIMILARITY = 0.5


@dataclass
class SplitProposal:
    anchors: tuple
    conditions: tuple
    vectors: np.ndarray


def conditional_proposals(attributions, active, encode_conditions):
    """Merge pairwise-compatible Conditional clusters into maximal 2–4-way proposals."""
    active = set(active)
    conditions, edges = {}, set()
    for item in attributions:
        if (not item["is_conflict"] or item["relation"] != "Conditional"
                or not set(item["pair"]).issubset(active)):
            continue
        a, b = item["pair"]
        conditions[a], conditions[b] = item["condition_a"], item["condition_b"]
        edges.add(frozenset((a, b)))
    groups = [group for size in range(2, min(4, len(conditions)) + 1)
              for group in combinations(conditions, size)
              if all(frozenset(pair) in edges for pair in combinations(group, 2))]
    # Do not compete against subsets that could win MDL merely by dropping other anchors.
    maximal = [group for group in groups
               if not any(set(group) < set(other) for other in groups)]
    return [SplitProposal(group, tuple(conditions[i] for i in group),
                          encode_conditions([conditions[i] for i in group])) for group in maximal]


def shannon_data_bits(indices, weights, labels):
    """L(D_m | m) = W(m) H(p_m), with the empty node contributing zero bits."""
    masses = {}
    for i in indices:
        masses[labels[i]] = masses.get(labels[i], 0.0) + float(weights[i])
    total = math.fsum(masses.values())
    return math.fsum(mass * math.log2(total / mass) for mass in masses.values() if mass > 0)


def split_weights(weights, groups):
    """Assignments are exclusive; abstained claims contribute to no child."""
    result = []
    for indices in groups:
        target = np.zeros_like(weights)
        target[indices] = weights[indices]
        result.append(target)
    return result


def mdl_gain(parent, groups, conditions, weights, labels, penalty):
    child_weights = split_weights(weights, groups)
    parent_bits = shannon_data_bits(parent, weights, labels)
    child_bits = [shannon_data_bits(indices, local, labels)
                  for indices, local in zip(groups, child_weights)]
    # A deterministic Unicode word/punctuation tokenizer defines |tokens(c)|.
    length = sum(len(re.findall(r"\w+|[^\w\s]", c)) for c in conditions)
    model_bits = math.log2(1 + length) + len(groups) - 1
    reduction = parent_bits - math.fsum(child_bits)
    return {"gain": reduction - penalty * model_bits, "data_gain_bits": reduction,
            "parent_data_bits": parent_bits, "child_data_bits": child_bits,
            "model_bits": model_bits, "penalty_bits": penalty * model_bits,
            "child_weights": [float(local.sum()) for local in child_weights],
            "condition_tokens": length}


def build_tree(active, proposals, vectors, weights, labels, config, claims):
    # Gate C: only sentence-grounded claims that passed Q's constraints may be assigned.
    active = [i for i in active if claims[i].get("satisfies_all_constraints") is True
              and claims[i].get("sentence_ids") and claims[i].get("support_span")]

    def grow(indices, path, depth, name, local_weights):
        bits = shannon_data_bits(indices, local_weights, labels)
        node = {"id": name, "indices": list(indices), "conditions": list(path),
                "claim_ids": [claims[i]["id"] for i in indices],
                "claim_weights": {claims[i]["id"]: float(local_weights[i]) for i in indices},
                # Derive membership solely from claims; never retrieve passages by path words.
                "evidence_ids": list(dict.fromkeys(claims[i]["source_id"] for i in indices)),
                "weight": float(local_weights[indices].sum()), "data_bits": bits,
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
            anchor_sides = {labels[i]: side for side, i in enumerate(proposal.anchors)}
            if len(anchor_sides) != len(proposal.anchors):
                raise ValueError("Split anchors must belong to distinct answer clusters")
            scores = vectors[indices] @ proposal.vectors.T
            groups = [[] for _ in proposal.anchors]
            dropped = []
            for i, similarities in zip(indices, scores):
                if labels[i] in anchor_sides:
                    groups[anchor_sides[labels[i]]].append(i)
                    continue
                ranked = np.argsort(-similarities, kind="stable")
                best, second = similarities[ranked[0]], similarities[ranked[1]]
                if (best >= MIN_ASSIGNMENT_SIMILARITY
                        and best - second >= config.soft_assignment_margin):
                    groups[ranked[0]].append(i)
                else:
                    dropped.append(i)
            values = mdl_gain(indices, groups, proposal.conditions, local_weights, labels, config.mdl_lambda)
            record = {**values, "anchors": list(proposal.anchors), "arity": len(groups),
                      "conditions": list(proposal.conditions), "child_indices": groups,
                      "dropped_indices": dropped, "dropped_weight": float(local_weights[dropped].sum())}
            node["candidate_splits"].append(record)
            choices.append((record, proposal))
        if not choices:
            node["stop_reason"] = "no_conditional_proposal"
            return node
        record, proposal = max(choices, key=lambda x: x[0]["gain"])
        if record["gain"] <= 0:
            node["stop_reason"] = "no_positive_mdl_gain"
            return node
        node["accepted_split"] = record
        child_weights = split_weights(local_weights, record["child_indices"])
        for side, group in enumerate(record["child_indices"]):
            node["children"].append(grow(group, (*path, proposal.conditions[side]), depth + 1,
                                         f"{name}.{side}", child_weights[side]))
        return node
    return grow(list(active), (), 0, "root", weights)


def leaves(node):
    if not node["children"]:
        return [node]
    return [leaf for child in node["children"] for leaf in leaves(child)]
