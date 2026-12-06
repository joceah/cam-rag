"""Claim-level condition trees with two-part Shannon description lengths in bits."""

import math
import re
from dataclasses import dataclass

import numpy as np


@dataclass
class SplitProposal:
    pair: tuple
    conditions: tuple
    vectors: np.ndarray


def shannon_data_bits(indices, weights, labels):
    """L(D_m | m) = W(m) H(p_m), with the empty node contributing zero bits."""
    masses = {}
    for i in indices:
        masses[labels[i]] = masses.get(labels[i], 0.0) + float(weights[i])
    total = math.fsum(masses.values())
    return math.fsum(mass * math.log2(total / mass) for mass in masses.values() if mass > 0)


def split_weights(weights, left, right):
    lw, rw = np.zeros_like(weights), np.zeros_like(weights)
    shared = set(left) & set(right)
    for indices, target in ((left, lw), (right, rw)):
        for i in indices:
            target[i] = weights[i] / (2 if i in shared else 1)
    return lw, rw


def mdl_gain(parent, left, right, conditions, weights, labels, penalty):
    left_weights, right_weights = split_weights(weights, left, right)
    parent_bits = shannon_data_bits(parent, weights, labels)
    left_bits = shannon_data_bits(left, left_weights, labels)
    right_bits = shannon_data_bits(right, right_weights, labels)
    # A deterministic Unicode word/punctuation tokenizer defines |tokens(c)|.
    length = sum(len(re.findall(r"\w+|[^\w\s]", c)) for c in conditions)
    model_bits = math.log2(1 + length) + 1
    reduction = parent_bits - left_bits - right_bits
    return {"gain": reduction - penalty * model_bits, "data_gain_bits": reduction,
            "parent_data_bits": parent_bits, "left_data_bits": left_bits, "right_data_bits": right_bits,
            "model_bits": model_bits, "penalty_bits": penalty * model_bits,
            "left_weight": float(left_weights.sum()), "right_weight": float(right_weights.sum()),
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
            if not set(proposal.pair).issubset(indices):
                continue
            scores = vectors[indices] @ proposal.vectors.T
            membership = scores >= scores.max(axis=1, keepdims=True) - config.soft_assignment_margin
            membership[indices.index(proposal.pair[0])] = [True, False]
            membership[indices.index(proposal.pair[1])] = [False, True]
            left = [i for i, sides in zip(indices, membership) if sides[0]]
            right = [i for i, sides in zip(indices, membership) if sides[1]]
            values = mdl_gain(indices, left, right, proposal.conditions, local_weights, labels, config.mdl_lambda)
            record = {**values, "pair": list(proposal.pair), "conditions": list(proposal.conditions),
                      "left_indices": left, "right_indices": right,
                      "shared_indices": sorted(set(left) & set(right))}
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
        child_weights = split_weights(local_weights, record["left_indices"], record["right_indices"])
        for side, key in enumerate(("left_indices", "right_indices")):
            node["children"].append(grow(record[key], (*path, proposal.conditions[side]), depth + 1,
                                         f"{name}.{side}", child_weights[side]))
        return node
    return grow(list(active), (), 0, "root", weights)


def leaves(node):
    if not node["children"]:
        return [node]
    return [leaf for child in node["children"] for leaf in leaves(child)]
