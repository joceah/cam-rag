"""Offline tree arithmetic/geometry over native Cindy Lou Who evidence."""

import json
import math
import unittest
from itertools import combinations, islice
from pathlib import Path

import numpy as np

from cam_rag.method.claims import index_sentences
from cam_rag.method.config import CamConfig
from cam_rag.method.generation import select_evidence
from cam_rag.method.splitting import (build_tree, conditional_proposals,
                                      leaves, mdl_gain)
from cam_fixtures import certify_node, checked_proposal, grounded_document, scope_support

ROOT = Path(__file__).resolve().parents[1]


class KWayTreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(islice(source, 210, 211)))
        by_id = {d["id"]: d for d in example["evidence"]}
        documents = [by_id[pid] for pid in ("F1", "F2", "F11", "F7", "F5", "F17", "F15", "F8")]
        tables = index_sentences(documents)
        cls.claims = []
        for i, doc in enumerate(documents):
            sid, span = next((sid, span) for sid, span in tables[doc["id"]].items() if "Cindy" in span)
            cls.claims.append({**grounded_document(doc, i + 1), "id": f"C{i+1}", "sentence_ids": [sid],
                               "support_span": span, "satisfies_all_constraints": True})

    def test_two_three_and_four_way_shannon_costs(self):
        for k in (2, 3, 4):
            with self.subTest(k=k):
                indices = list(range(k))
                groups = [[i] for i in indices]
                conditions = ("one", "two", "three", "four")[:k]
                weights, labels = np.ones(k), np.arange(k)
                values = mdl_gain(indices, groups, conditions, weights, labels, .1)
                self.assertAlmostEqual(values["data_gain_bits"], k * math.log2(k))
                self.assertAlmostEqual(values["model_bits"], math.log2(1 + k) + k - 1)
                self.assertAlmostEqual(values["gain"], k * math.log2(k) - .1 * (math.log2(1 + k) + k - 1))
                tree = build_tree(indices, [checked_proposal(tuple(indices), conditions, np.eye(k), self.claims)],
                                  np.eye(k), weights, labels, CamConfig(max_depth=1), self.claims[:k])
                self.assertEqual(len(tree["children"]), k)
                self.assertEqual(tree["accepted_split"]["arity"], k)
                self.assertEqual(sum(child["weight"] for child in tree["children"]), float(k))

    def test_only_anchor_claims_are_fixed_and_same_answer_can_have_another_scope(self):
        similarities = np.array([
            [1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.],
            [0., 0., 0., 1.],  # Same answer as C1, but its independently supported scope is C4's.
            [.49, .2, .2, .1],  # Below the absolute threshold.
            [.7, .69, 0., 0.],  # Ambiguous.
            [.5, .375, 0., 0.]])  # Exact min similarity and exact margin.
        residual = np.sqrt(np.maximum(0, 1 - (similarities ** 2).sum(axis=1)))
        vectors = np.column_stack((similarities, residual))
        claims = [{**c, "local_scope": [scope_support(c, "scope", scope)]} for c, scope in zip(
            self.claims, ("film", "stage", "tour", "television", "television", "film", "film", "film"))]
        proposal = checked_proposal((0, 1, 2, 3), ("film", "stage", "tour", "television"), np.eye(5)[:4], claims)
        weights, labels = np.ones(8), np.array([0, 1, 2, 3, 0, 4, 5, 6])
        tree = build_tree(list(range(8)), [proposal], vectors, weights, labels,
                          CamConfig(mdl_lambda=0, soft_assignment_margin=.125), claims)
        self.assertEqual([v["indices"] for v in tree["children"]], [[0, 7], [1], [2], [3, 4]])
        self.assertEqual(tree["accepted_split"]["residual_indices"], [5, 6])
        self.assertEqual(tree["accepted_split"]["residual_weight"], 2.)
        self.assertEqual(sum(v["weight"] for v in tree["children"]) + 2., tree["weight"])
        for leaf in leaves(tree):
            self.assertEqual(set(leaf["evidence_ids"]), {self.claims[i]["source_id"] for i in leaf["indices"]})

    def test_conditional_cliques_are_multiway_and_never_merge_noise_edges(self):
        attrs = [{"pair": [a, b], "condition_a": f"scope {a}", "condition_b": f"scope {b}",
                  "scope_a": scope_support(self.claims[a], "scope", f"scope {a}"),
                  "scope_b": scope_support(self.claims[b], "scope", f"scope {b}"),
                  "is_conflict": True, "relation": "Conditional"} for a, b in combinations(range(4), 2)]
        encode = lambda texts: np.eye(len(texts))
        proposals = conditional_proposals(attrs, range(4), encode)
        self.assertEqual([p.anchors for p in proposals], [(0, 1, 2, 3)])
        attrs[2]["relation"] = "Noise"  # Edge 0–3.
        proposals = conditional_proposals(attrs, range(4), encode)
        self.assertEqual({frozenset(p.anchors) for p in proposals}, {frozenset((0, 1, 2)), frozenset((1, 2, 3))})
        pair = conditional_proposals(attrs[:1], range(4), encode)
        self.assertEqual(pair[0].anchors, (0, 1))

    def test_max_depth_remains_recursive_and_default_config_is_one(self):
        self.assertEqual(CamConfig.load(ROOT / "configs/cam_rag.json").max_depth, 1)
        vectors = np.array([[1., 0.], [1., 0.], [.8, .6], [.8, -.6]])
        claims = [{**c, "local_scope": [scope_support(c, "scope", "first scope")]} for c in self.claims[:4]]
        proposals = [checked_proposal((0, 1), ("first scope", "second scope"), np.array([[1., 0.], [-1., 0.]]), claims),
                     checked_proposal((2, 3), ("third scope", "fourth scope"), np.array([[.8, .6], [0., -1.]]), claims, "version")]
        for depth, count in ((0, 1), (1, 2), (2, 3)):
            tree = build_tree(list(range(4)), proposals, vectors, np.array([3., 3., 1., 1.]), np.arange(4),
                              CamConfig(max_depth=depth, mdl_lambda=0), claims)
            self.assertEqual(len(leaves(tree)), count)

    def test_zero_mdl_gain_does_not_split(self):
        # Two equiprobable answers give 2 bits; three condition tokens give model_bits=3.
        proposal = checked_proposal((0, 1), ("a", "b c"), np.eye(2), self.claims)
        tree = build_tree([0, 1], [proposal], np.eye(2), np.ones(2), np.arange(2),
                          CamConfig(mdl_lambda=2 / 3), self.claims[:2])
        self.assertEqual(tree["candidate_splits"][0]["gain"], 0.)
        self.assertEqual(tree["stop_reason"], "no_positive_mdl_gain")

    def test_real_question5_source_order_preserves_core_passages(self):
        fixture = json.loads((ROOT / "tests/fixtures/cam_engineering_regressions_real.json").read_text(encoding="utf-8"))
        case = fixture["evidence_case5"]
        by_id = {d["id"]: d for d in case["documents"]}
        case["claims"] = [{**grounded_document(by_id[c["source_id"]], int(c["sentence_ids"][0].split("-")[0][1:])),
                           **c, "validation_status": "valid"} for c in case["claims"]]
        for node in case["nodes"]:
            anchor = max(node["indices"], key=lambda i: by_id[case["claims"][i]["source_id"]]["source_score"])
            certify_node(node, case["claims"], anchor)
        selected, branches = select_evidence(case["nodes"], case["claims"], case["documents"], 5)
        self.assertTrue({"F2", "F7"} <= {d["id"] for d in selected})
        self.assertEqual(len(selected), 5)
        for branch in branches:
            self.assertEqual(len(branch["evidence_ids"]), len(set(branch["evidence_ids"])))
        # Changing local Claim weights cannot change the within-leaf passage priority.
        for node in case["nodes"]:
            node["claim_weights"] = {key: 1000. / (i + 1) for i, key in enumerate(reversed(node["claim_weights"]))}
        repeated, _ = select_evidence(case["nodes"], case["claims"], case["documents"], 5)
        self.assertEqual([d["id"] for d in repeated], [d["id"] for d in selected])


if __name__ == "__main__":
    unittest.main()
