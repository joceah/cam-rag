"""Answer equivalence clusters and logarithmically smoothed evidence weights."""

import math
import re
from collections import Counter

import numpy as np


def answer_key(text):
    """Keep articles, numbers and decimal punctuation; these can be answers."""
    return " ".join(re.findall(r"[+-]?\d+(?:[.,]\d+)*(?:%|\b)|\w+", text.casefold()))


NUMBER_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    map(str, range(21))))


def answer_signature(text):
    """A high cosine alone cannot equate different quantities or opposite polarity."""
    words = answer_key(text).split()
    numbers = tuple(NUMBER_WORDS.get(w, w) for w in words if w in NUMBER_WORDS or re.search(r"\d", w))
    negative = bool(re.search(r"\b(?:no|not|never|neither|without)\b|n['’]t\b", text.casefold()))
    return numbers, negative


def cluster_claims(claims, vectors, threshold):
    """Stable complete-link clusters; every embedded match must pass the threshold.

    Exact normalized answers always match. Numeric/polarity signatures guard the
    cosine path against merging e.g. 'four minutes' and 'three minutes'.
    """
    keys = [answer_key(c["answer"]) for c in claims]
    signatures = [answer_signature(c["answer"]) for c in claims]
    clusters, labels = [], np.empty(len(claims), dtype=int)
    for i in range(len(claims)):
        for label, members in enumerate(clusters):
            if all(keys[i] == keys[j] or (signatures[i] == signatures[j]
                   and float(vectors[i] @ vectors[j]) >= threshold) for j in members):
                members.append(i)
                labels[i] = label
                break
        else:
            labels[i] = len(clusters)
            clusters.append([i])
    return clusters, labels


def smoothed_weights(claims, clusters):
    """Smoothed cluster masses, distinct from within-leaf passage priorities.

    raw(u) = sigmoid(cosine_relevance) * source_prior / claims_in_passage
    W_y = log2(1 + sum(raw(u) for u in y)); distribute W_y in raw proportions.
    These masses define entropy and leaf W, never the within-leaf passage order.
    Missing source priors explicitly mean 1.0, not independently verified truth.
    """
    counts = Counter(c["source_id"] for c in claims)
    raw = np.empty(len(claims), dtype=float)
    for i, claim in enumerate(claims):
        prior = claim.get("source_reliability", 1.0)
        relevance = claim["retrieval_score"]
        if not math.isfinite(prior) or not 0 < prior <= 1:
            raise ValueError(f"Invalid source_reliability for {claim['id']}")
        if not math.isfinite(relevance) or not -1.000001 <= relevance <= 1.000001:
            raise ValueError(f"Invalid cosine retrieval_score for {claim['id']}")
        raw[i] = prior / (1 + math.exp(-relevance)) / counts[claim["source_id"]]
    weights = np.zeros(len(claims), dtype=float)
    for indices in clusters:
        mass = float(raw[indices].sum())
        weights[indices] = raw[indices] * math.log2(1 + mass) / mass
    return weights
