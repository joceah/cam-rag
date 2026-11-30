"""Algorithm invariants and regression cases from real baseline responses.

Real NLI and LLM integration are run separately and retained under results/.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from cam_rag.method.abduction import arbitrate, date_interval, validate_attribution
from cam_rag.method.config import CamConfig, StageOutputError
from cam_rag.method.generation import aggregate, route
from cam_rag.method.splitting import SplitProposal, build_tree, conflict_entropy, mdl_gain
from cam_rag.structured import parse_structured

ROOT = Path(__file__).resolve().parents[1]


def real_example(relative):
    with (ROOT / "data/normalized" / relative).open(encoding="utf-8") as f:
        return json.loads(next(f))


class CamMethodTests(unittest.TestCase):
    def test_real_saved_response_recovery_and_ambiguity(self):
        rows = json.loads((ROOT / "tests/fixtures/real_llama_parse_failures.json").read_text(encoding="utf-8"))
        expected = {"conditionalqa:v1_0:dev:89": "", "faitheval:inconsistent:test:1405": "248.48",
                    "faitheval:inconsistent:test:18": "conflict"}
        for row in rows:
            prediction, _ = parse_structured(row["raw_response"], [{"id": i} for i in row["evidence_ids"]],
                                             row["dataset"], row["method"], row["finish_reason"])
            if row["id"] in expected:
                self.assertIsNone(prediction["parse_error"], row["id"])
                self.assertEqual(prediction["final_answer"], expected[row["id"]])
            else:
                self.assertIsNotNone(prediction["parse_error"], row["id"])

    def test_mdl_hand_calculated_boundary_and_mass_conservation(self):
        example = real_example("faitheval/inconsistent/test.jsonl")
        docs = example["evidence"][:2]
        self.assertEqual(len(docs), 2)
        weights = np.array([1., 1.])
        contra = np.array([[0., 1.], [1., 0.]])
        vectors = np.eye(2)
        conditions = ("condition A", "condition B")
        values = mdl_gain([0, 1], [0], [1], conditions, weights, contra, 0)
        self.assertAlmostEqual(values["gain"], 1.)
        self.assertAlmostEqual(values["complexity"], math.log(5) / (1 + math.log(2)))
        proposal = SplitProposal((0, 1), conditions, vectors)
        settings = CamConfig.load(ROOT / "configs/cam_rag.json")
        tree = build_tree([0, 1], [proposal], vectors, weights, contra, settings, docs)
        self.assertEqual([n["indices"] for n in tree["children"]], [[0], [1]])
        self.assertEqual(sum(n["weight"] for n in tree["children"]), tree["weight"])
        strict = CamConfig(**{**settings.__dict__, "mdl_lambda": 10})
        rejected = build_tree([0, 1], [proposal], vectors, weights, contra, strict, docs)
        self.assertEqual(rejected["stop_reason"], "no_positive_mdl_gain")
        self.assertEqual(conflict_entropy([0], weights, contra), 0)

    def test_grounding_rejects_invented_quotes_on_real_documents(self):
        docs = real_example("faitheval/inconsistent/test.jsonl")["evidence"][:2]
        item = {"is_conflict": True, "relation": "Conditional", "condition_a": "first condition", "condition_b": "second condition",
                "quote_a": docs[0]["text"][:80], "quote_b": docs[1]["text"][:80]}
        self.assertEqual(validate_attribution(item, (0, 1), docs)["pair"], [0, 1])
        item["quote_a"] = "THIS SENTENCE IS ABSENT FROM THE SOURCE"
        with self.assertRaisesRegex(StageOutputError, "verbatim"):
            validate_attribution(item, (0, 1), docs)

    def test_temporal_supersession_and_noise_ties_are_distinct(self):
        self.assertEqual(date_interval("2020-02")[1].day, 29)
        attributions = [{"is_conflict": True, "relation": "Temporal", "older": 0, "newer": 1, "pair": [0, 1]},
                        {"is_conflict": True, "relation": "Noise", "pair": [0, 1]}]
        active, excluded = arbitrate(attributions, np.array([.9, .4]), 2, .1)
        self.assertEqual(active, [1])
        self.assertEqual(excluded[0]["reason"], "superseded")
        active, excluded = arbitrate([{"is_conflict": True, "relation": "Noise", "pair": [0, 1]}], np.ones(2), 2, .1)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])
        temporal = [{"is_conflict": True, "relation": "Temporal", "older": 0, "newer": 1,
                     "pair": [0, 1], "date_a": "2000", "date_b": "2010"}]
        active, _ = arbitrate(temporal, np.ones(2), 2, .1, query_date="2005")
        self.assertEqual(active, [0])
        active, _ = arbitrate(temporal, np.ones(2), 2, .1, query_date="1990")
        self.assertEqual(active, [])
        active, _ = arbitrate(temporal, np.ones(2), 2, .1, query_date="2010")
        self.assertEqual(active, [0, 1])
        active, excluded = arbitrate([{"is_conflict": False, "relation": "Noise", "pair": [0, 1]}], np.array([.1, .9]), 2, .1)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])

    def test_choice_options_are_not_a_binding_query_condition(self):
        example = real_example("faitheval/counterfactual/test.jsonl")
        tree = {"children": [{"id": "a", "conditions": ["first"], "children": []},
                             {"id": "b", "conditions": ["second"], "children": []}]}
        def no_embedding(_):
            self.fail("Choice options must not trigger condition routing")
        nodes, trace = route(tree, example, no_embedding)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(trace["mode"], "all_branches")

    def test_disagreeing_branches_are_not_silently_collapsed(self):
        example = real_example("faitheval/counterfactual/test.jsonl")
        branches = [{"prediction": {"answers": [], "final_answer": a}} for a in ("A", "B")]
        self.assertEqual(aggregate(branches, example)["final_answer"], "")
        example = real_example("faitheval/inconsistent/test.jsonl")
        self.assertEqual(aggregate(branches, example)["final_answer"], "conflict")


if __name__ == "__main__":
    unittest.main()
