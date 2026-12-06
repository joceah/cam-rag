"""ID-based abduction regressions on saved Qwen responses, without LLM calls."""

import json
import unittest
from pathlib import Path

import numpy as np

from cam_rag.method.abduction import (normalize_joint_abduction, parse_joint_abduction,
                                      validate_joint_abduction)
from cam_rag.method.config import StageOutputError
from cam_rag.method.splitting import conditional_proposals

ROOT = Path(__file__).resolve().parents[1]


class IdAbductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((ROOT / "tests/fixtures/cam_engineering_regressions_real.json")
                              .read_text(encoding="utf-8"))["cases"]

    def test_saved_responses_parse_but_cannot_invent_new_semantic_gate_results(self):
        for case in self.cases:
            with self.subTest(id=case["id"]):
                data = parse_joint_abduction(case["raw_response"], case["selected"], case["claims"])
                accepted, rejected = validate_joint_abduction(data, case["selected"], case["claims"])
                self.assertTrue(rejected)
                self.assertEqual(len(data["clusters"]), 4)
                self.assertEqual(accepted, [])
                self.assertTrue(all("scope" not in entry for entry in data["clusters"]))
                proposals = conditional_proposals(accepted, range(4), lambda texts: np.eye(4)[:len(texts)])
                self.assertEqual(proposals, [])

    def test_legacy_pair_and_cluster_condition_shapes_map_by_known_ids(self):
        case = self.cases[0]
        selected, claims = case["selected"][:2], case["claims"]
        a, b = [v["cluster_id"] for v in selected]
        relation = {"a": a, "b": b, "is_conflict": True, "relation": "Conditional", "reason": "Distinct contexts."}
        values = [
            {"relations": [{**relation, "condition_a": "context A", "condition_b": "context B",
                            "quote_a": "a model copy is not evidence", "quote_b": "another invalid copy"}]},
            {"conditions": {a: "context A", b: "context B"}, "relations": [relation]},
            {"cluster_conditions": ["context A", "context B"], "relations": [relation]},
            {"cluster_conditions": [{"cluster_id": a, "condition": "context A"},
                                     {"cluster_id": b, "condition": "context B"}], "relations": [relation]},
            {"clusters": {a: {"condition": "context A"}, b: {"condition": "context B"}}, "relations": [relation]},
            {a: "context A", b: "context B", "relations": [relation]},
            {"condition_a": "context A", "condition_b": "context B", "is_conflict": True,
             "relation": "Conditional", "reason": "Distinct contexts."},
            {"condition_a": "context A", "condition_b": "context B", "relations": [relation]},
        ]
        for value in values:
            with self.subTest(shape=list(value)):
                data = parse_joint_abduction(json.dumps(value), selected, claims)
                accepted, rejected = validate_joint_abduction(data, selected, claims)
                self.assertTrue(rejected)
                self.assertEqual(accepted, [])
                self.assertEqual([v["claim_id"] for v in data["clusters"]],
                                 [claims[v["claim_index"]]["id"] for v in selected])
                self.assertEqual([v["condition"] for v in data["clusters"]], ["context A", "context B"])

    def test_conflicting_conditions_and_claim_ids_are_not_silently_merged(self):
        case = self.cases[0]
        selected, claims = case["selected"][:3], case["claims"]
        a, b, c = [v["cluster_id"] for v in selected]
        relation = {"is_conflict": True, "relation": "Conditional", "reason": "Different contexts."}
        data = {"relations": [
            {**relation, "a": a, "b": b, "condition_a": "first", "condition_b": "second"},
            {**relation, "a": a, "b": c, "condition_a": "inconsistent first", "condition_b": "third"}]}
        with self.assertRaisesRegex(StageOutputError, "Conflicting"):
            normalize_joint_abduction(data, selected, claims)
        data["relations"][1]["condition_a"] = "first"
        data["relations"][0]["claim_id_a"] = claims[selected[0]["claim_index"]]["id"]
        data["relations"][1]["claim_id_a"] = "C999"
        with self.assertRaisesRegex(StageOutputError, "Conflicting pair claim IDs"):
            normalize_joint_abduction(data, selected, claims)

    def test_unknown_or_cross_cluster_claim_id_is_not_replaced(self):
        case = self.cases[0]
        data = parse_joint_abduction(case["raw_response"], case["selected"], case["claims"])
        for entry in data["clusters"]:
            entry.update(scope=None, claim_status="valid")
        for entry in data["relations"]:
            entry["reason_type"] = "conditional_coexistence" if entry["relation"] == "Conditional" else "same_scope_conflict"
        for value in ("C999", case["claims"][1]["id"]):
            with self.subTest(claim_id=value):
                data["clusters"][0]["claim_id"] = value
                accepted, rejected = validate_joint_abduction(data, case["selected"], case["claims"])
                self.assertTrue(any("representative" in v["reason"] for v in rejected))
                first = case["selected"][0]["cluster_id"]
                self.assertTrue(all(first not in v["cluster_pair"] for v in accepted))

    def test_unmappable_or_incomplete_components_require_format_repair(self):
        case = self.cases[0]
        for text in ('not JSON', '{"clusters":[', '{"relations":null}',
                     '{"clusters":42,"relations":[]}', '{"clusters":[],"relations":[]}'):
            with self.subTest(text=text):
                with self.assertRaises(StageOutputError):
                    parse_joint_abduction(text, case["selected"], case["claims"])
        # A complete cluster object from a truncated wrapper cannot stand in for the whole result.
        fragment = json.dumps({"cluster_id": case["selected"][0]["cluster_id"], "condition": "one context"})
        with self.assertRaises(StageOutputError):
            parse_joint_abduction(fragment, case["selected"], case["claims"])


if __name__ == "__main__":
    unittest.main()
