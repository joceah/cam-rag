"""Weighted conflict entropy and greedy positive-MDL binary condition trees."""

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass
class SplitProposal:
    pair: tuple
    conditions: tuple
    vectors: np.ndarray


def conflict_entropy(indices, weights, contradiction):
    pairs = list(combinations(indices, 2))
    normalizer = math.fsum(weights[i] * weights[j] for i, j in pairs)
    numerator = math.fsum(weights[i] * weights[j] * contradiction[i, j] for i, j in pairs)
    return numerator / (normalizer + 1e-12)


def mdl_gain(parent, left, right, conditions, weights, contradiction, penalty):
    total = float(weights[parent].sum())
    wl, wr = float(weights[left].sum()), float(weights[right].sum())
    length = sum(len(re.findall(r"\w+", c)) for c in conditions)
    complexity = math.log1p(length) / (1 + math.log1p(min(wl, wr)))
    reduction = (conflict_entropy(parent, weights, contradiction)
                 - wl / total * conflict_entropy(left, weights, contradiction)
                 - wr / total * conflict_entropy(right, weights, contradiction))
    return {"gain": reduction - penalty * complexity, "entropy_reduction": reduction,
            "complexity": complexity, "left_weight": wl, "right_weight": wr,
            "condition_length_words": length}


def build_tree(active, proposals, vectors, weights, contradiction, config, documents):
    def grow(indices, path, depth, name):
        node = {"id": name, "indices": list(indices), "conditions": list(path),
                "evidence_ids": [documents[i]["id"] for i in indices],
                "weight": float(weights[indices].sum()),
                "conflict_entropy": conflict_entropy(indices, weights, contradiction),
                "children": [], "candidate_splits": []}
        if len(indices) < 2 or depth >= config.max_depth:
            node["stop_reason"] = "singleton_or_empty" if len(indices) < 2 else "max_depth"
            return node
        choices = []
        for proposal in proposals:
            if not set(proposal.pair).issubset(indices):
                continue
            membership = np.argmax(vectors[indices] @ proposal.vectors.T, axis=1)
            # Grounded source pair anchors are on opposite sides; ties elsewhere choose side 0.
            membership[indices.index(proposal.pair[0])] = 0
            membership[indices.index(proposal.pair[1])] = 1
            left = [i for i, side in zip(indices, membership) if side == 0]
            right = [i for i, side in zip(indices, membership) if side == 1]
            values = mdl_gain(indices, left, right, proposal.conditions, weights, contradiction, config.mdl_lambda)
            record = {**values, "pair": list(proposal.pair), "conditions": list(proposal.conditions),
                      "left_indices": left, "right_indices": right}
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
        for side, key in enumerate(("left_indices", "right_indices")):
            node["children"].append(grow(record[key], (*path, proposal.conditions[side]), depth + 1, f"{name}.{side}"))
        return node
    return grow(list(active), (), 0, "root")


def leaves(node):
    if not node["children"]:
        return [node]
    return [leaf for child in node["children"] for leaf in leaves(child)]
