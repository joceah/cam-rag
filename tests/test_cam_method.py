"""Offline V2 invariants and regressions on native inputs and saved model responses."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from cam_rag.baselines.prompts import answer_contract
from cam_rag.method.abduction import (ABDUCTION_SCHEMA, arbitrate, date_interval,
                                      validate_attribution, validate_joint_abduction)
from cam_rag.method.config import CamConfig, StageOutputError
from cam_rag.method.claims import claim_schema, materialize_claims
from cam_rag.method.conflicts import answer_key, cluster_claims, smoothed_weights
from cam_rag.method.generation import route, strict_degeneration, tree_prompt
from cam_rag.method.splitting import SplitProposal, build_tree, mdl_gain, shannon_data_bits, split_weights
from cam_rag.prompts import build_prompt
from cam_rag.structured import parse_structured

ROOT = Path(__file__).resolve().parents[1]


def real_example(relative):
    with (ROOT / "data/normalized" / relative).open(encoding="utf-8") as f:
        return json.loads(next(f))


class CamMethodTests(unittest.TestCase):
    def test_unsplit_tree_uses_dataset_output_contract(self):
        for source in ("condambigqa/train.jsonl", "faitheval/inconsistent/test.jsonl",
                       "faitheval/counterfactual/test.jsonl", "faitheval/unanswerable/test.jsonl"):
            example = real_example(source)
            docs = example["evidence"][:5]
            branches = [{"node_id": "root", "conditions": [], "evidence_ids": [d["id"] for d in docs]}]
            self.assertTrue(strict_degeneration(branches))
            prompt = tree_prompt(example, docs, branches)
            if example["dataset"] == "condambigqa":
                self.assertEqual(prompt, build_prompt(example, docs, "condition_first"))
            else:
                self.assertIn(answer_contract(example), prompt)
                self.assertNotIn('"conditions":', prompt)

    def test_unsplit_conditionalqa_uses_exact_flat_prompt_even_with_noise(self):
        example = real_example("conditionalqa/dev.jsonl")
        docs = example["evidence"][:5]
        branches = [{"node_id": "root", "conditions": [], "evidence_ids": [d["id"] for d in docs]}]
        self.assertTrue(example["query_context"]["scenario"])
        self.assertTrue(strict_degeneration(branches))
        prompt = tree_prompt(example, docs, branches)
        self.assertIn(answer_contract(example), prompt)
        self.assertIn('"condition_citations":', prompt)
        self.assertNotIn('"conditions":', prompt)
        self.assertEqual(prompt, build_prompt(example, docs, "flat"))
        self.assertNotIn('First field: "reasoning"', prompt)
        noisy = tree_prompt(example, docs, branches, [{"cluster_pair": ["Y1", "Y2"], "answers": ["yes", "no"]}])
        self.assertEqual(noisy, prompt)

    def test_split_tree_preserves_native_contract_and_global_fragment_labels(self):
        for source in ("conditionalqa/train.jsonl", "faitheval/inconsistent/test.jsonl"):
            example = real_example(source)
            docs = example["evidence"][:2]
            branches = [{"node_id": f"leaf{i}", "conditions": ["supported scope"],
                         "evidence_ids": [doc["id"]],
                         "claims": [{"source_id": doc["id"], "quote": doc["text"][:40]}]}
                        for i, doc in enumerate(docs)]
            prompt = tree_prompt(example, docs, branches)
            self.assertFalse(strict_degeneration(branches))
            self.assertIn(answer_contract(example), prompt)
            self.assertIn('"support_spans"', prompt)
            self.assertIn('"fragment": "Fragment 2"', prompt)
            self.assertNotIn("First identify applicable conditions", prompt)
            if example["dataset"] == "faitheval":
                self.assertIn('return {"answer":"conflict"}', prompt)
                self.assertNotIn('First field: "reasoning"', prompt)
            else:
                self.assertLess(prompt.index('"reasoning"'), prompt.index('"answers"'))
                self.assertIn("Do not list inapplicable branches", prompt)
                self.assertNotIn("Generate all answers together", prompt)
                self.assertNotIn("Cover all source-supported interpretations", prompt)

    def test_conditional_scenario_routes_to_one_highest_scoring_leaf(self):
        example = real_example("conditionalqa/dev.jsonl")
        tree = {"id": "root", "children": [
            {"id": "left", "conditions": [example["evidence"][0]["text"]], "children": []},
            {"id": "right", "conditions": [example["query_context"]["scenario"]], "children": []}]}
        def encode(texts):
            self.assertEqual(texts[0], example["query_context"]["scenario"])
            return np.array([[1., 0.], [0., 1.], [1., 0.]])
        chosen, trace = route(tree, example, encode)
        self.assertEqual([node["id"] for node in chosen], ["right"])
        self.assertEqual(trace["mode"], "explicit_context")
        self.assertEqual(trace["selected"], "right")

    def test_close_routing_scores_return_all_leaves_in_stable_descending_order(self):
        example = real_example("conditionalqa/dev.jsonl")
        tree = {"children": [{"id": name, "conditions": [name], "children": []}
                             for name in ("low", "runner_up", "best")]}
        for scores, expected, mode in (([0.1, 0.70, 0.74], ["best", "runner_up", "low"], "soft_all_branches"),
                                       ([0.0, 0.0, 0.05], ["best"], "explicit_context"),
                                       ([0.1, 0.7, 0.7], ["runner_up", "best", "low"], "soft_all_branches")):
            with self.subTest(scores=scores):
                chosen, trace = route(tree, example, lambda texts: np.array([[1.], *[[s] for s in scores]]))
                self.assertEqual([node["id"] for node in chosen], expected)
                self.assertEqual(trace["mode"], mode)

    def test_tree_context_shares_global_fragment_labels(self):
        example = real_example("condambigqa/train.jsonl")
        docs = example["evidence"][:3]
        branches = [{"node_id": "left", "conditions": ["in casual mode"],
                     "evidence_ids": [docs[0]["id"], docs[1]["id"]], "claims": []},
                    {"node_id": "right", "conditions": ["in ranked mode"],
                     "evidence_ids": [docs[1]["id"], docs[2]["id"]], "claims": []}]
        prompt = tree_prompt(example, docs, branches)
        self.assertFalse(strict_degeneration(branches))
        paths = json.loads(prompt.split("Condition tree (paths and assigned fragments):\n", 1)[1]
                           .split("\nUse this tree", 1)[0])
        self.assertEqual(paths[0]["fragments"], ["Fragment 1", "Fragment 2"])
        self.assertEqual(paths[1]["fragments"], ["Fragment 2", "Fragment 3"])
        self.assertEqual(paths[1]["conditions"], ["in ranked mode"])

    def test_split_faitheval_other_tasks_keep_their_native_rule(self):
        for task in ("counterfactual", "unanswerable"):
            example = real_example(f"faitheval/{task}/test.jsonl")
            docs = example["evidence"][:2]
            branches = [{"node_id": key, "conditions": ["supported scope"],
                         "evidence_ids": [d["id"] for d in docs], "claims": []}
                        for key in ("left", "right")]
            prompt = tree_prompt(example, docs, branches)
            self.assertIn(answer_contract(example), prompt)
            self.assertNotIn('return {"answer":"conflict"}', prompt)

    def test_real_within_passage_answers_trigger_divergence(self):
        example = real_example("condambigqa/train.jsonl")
        doc = next(d for d in example["evidence"] if d["id"] == "F2")
        quote = "Matches last only four minutes for a casual and three minutes for a ranked."
        self.assertIn(quote, doc["text"])
        claims, rejected = materialize_claims({"F2": [
            {"answer": "four minutes", "statement": "A casual match lasts four minutes.", "quote": quote},
            {"answer": "three minutes", "statement": "A ranked match lasts three minutes.", "quote": quote}]}, [doc], 0)
        self.assertEqual(rejected, [])
        # Deliberately identical vectors: distinct quantities must remain distinct.
        clusters, labels = cluster_claims(claims, np.ones((2, 1)), .85)
        self.assertEqual(clusters, [[0], [1]])
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual([c["source_id"] for c in claims], ["F2", "F2"])

    def test_shared_membership_conserves_weight(self):
        docs = [{**d, "source_id": d["id"]} for d in real_example("condambigqa/train.jsonl")["evidence"][:3]]
        weights = np.ones(3)
        labels = np.array([0, 1, 0])
        vectors = np.array([[1., 0.], [0., 1.], [0.7, 0.7]])
        proposal = SplitProposal((0, 1), ("in casual mode", "in ranked mode"), np.eye(2))
        settings = CamConfig(mdl_lambda=0, max_depth=1)
        tree = build_tree([0, 1, 2], [proposal], vectors, weights, labels, settings, docs)
        self.assertEqual([n["indices"] for n in tree["children"]], [[0, 2], [1, 2]])
        self.assertAlmostEqual(sum(n["weight"] for n in tree["children"]), tree["weight"])

    def test_real_saved_response_first_object_policy_and_truncation(self):
        rows = json.loads((ROOT / "tests/fixtures/real_llama_parse_failures.json").read_text(encoding="utf-8"))
        expected = {"conditionalqa:v1_0:dev:89": "", "faitheval:inconsistent:test:1405": "248.48",
                    "faitheval:inconsistent:test:18": "conflict"}
        for row in rows:
            prediction, _ = parse_structured(row["raw_response"], [{"id": i} for i in row["evidence_ids"]],
                                             row["dataset"], row["method"], row["finish_reason"])
            if row["finish_reason"] != "length":
                self.assertIsNone(prediction["parse_error"], row["id"])
                if row["id"] in expected:
                    self.assertEqual(prediction["final_answer"], expected[row["id"]])
            else:
                self.assertIsNotNone(prediction["parse_error"], row["id"])

    def test_first_json_object_wins_over_trailing_text_and_later_answers(self):
        example = real_example("faitheval/inconsistent/test.jsonl")
        for suffix in ("}", " trailing explanation", '\n{"answer":"Hulu"}'):
            prediction, strategy = parse_structured('{"answer":"Sky"}' + suffix,
                                                     example["evidence"], "faitheval", "flat", "stop")
            self.assertIsNone(prediction["parse_error"])
            self.assertEqual(prediction["final_answer"], "Sky")
            self.assertEqual(strategy, "first_complete_object")
        prediction, _ = parse_structured('{"notes":[]}\n{"answer":"conflict"}',
                                          example["evidence"], "faitheval", "flat", "stop")
        self.assertIsNotNone(prediction["parse_error"])

    def test_mdl_hand_calculated_boundary_and_mass_conservation(self):
        example = real_example("faitheval/inconsistent/test.jsonl")
        docs = [{**d, "source_id": d["id"]} for d in example["evidence"][:2]]
        self.assertEqual(len(docs), 2)
        weights = np.array([1., 1.])
        labels = np.array([0, 1])
        vectors = np.eye(2)
        conditions = ("condition A", "condition B")
        values = mdl_gain([0, 1], [0], [1], conditions, weights, labels, 0)
        self.assertAlmostEqual(values["gain"], 2.)
        self.assertAlmostEqual(values["model_bits"], math.log2(5) + 1)
        proposal = SplitProposal((0, 1), conditions, vectors)
        settings = CamConfig.load(ROOT / "configs/cam_rag.json")
        tree = build_tree([0, 1], [proposal], vectors, weights, labels, settings, docs)
        self.assertEqual([n["indices"] for n in tree["children"]], [[0], [1]])
        self.assertEqual(sum(n["weight"] for n in tree["children"]), tree["weight"])
        strict = CamConfig(**{**settings.__dict__, "mdl_lambda": 10})
        rejected = build_tree([0, 1], [proposal], vectors, weights, labels, strict, docs)
        self.assertEqual(rejected["stop_reason"], "no_positive_mdl_gain")
        self.assertEqual(shannon_data_bits([0], weights, labels), 0)
        self.assertEqual(shannon_data_bits([], weights, labels), 0)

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
        claims = [{"quote": "in 2000"}, {"quote": "in 2010"}]
        groups = [[0], [1]]
        attributions = [{"is_conflict": True, "relation": "Temporal", "older": 0, "newer": 1,
                         "date_a": "2000", "date_b": "2010", "pair": [0, 1]},
                        {"is_conflict": True, "relation": "Noise", "pair": [0, 1]}]
        active, excluded = arbitrate(attributions, np.array([.9, .4]), groups, .1, claims)
        self.assertEqual(active, [1])
        self.assertEqual(excluded[0]["reason"], "superseded")
        active, excluded = arbitrate([{"is_conflict": True, "relation": "Noise", "pair": [0, 1]}], np.ones(2), groups, .1, claims)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])
        temporal = [{"is_conflict": True, "relation": "Temporal", "older": 0, "newer": 1,
                     "pair": [0, 1], "date_a": "2000", "date_b": "2010"}]
        active, _ = arbitrate(temporal, np.ones(2), groups, .1, claims, query_date="2005")
        self.assertEqual(active, [0])
        active, _ = arbitrate(temporal, np.ones(2), groups, .1, claims, query_date="1990")
        self.assertEqual(active, [])
        active, _ = arbitrate(temporal, np.ones(2), groups, .1, claims, query_date="2010")
        self.assertEqual(active, [0, 1])
        active, excluded = arbitrate([{"is_conflict": False, "relation": "Noise", "pair": [0, 1]}], np.array([.1, .9]), groups, .1, claims)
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

    def test_smoothed_cluster_mass_on_saved_real_echoes(self):
        fixture = json.loads((ROOT / "tests/fixtures/stress_echoes_real.json").read_text(encoding="utf-8"))
        claims = [{"id": f"C{i}", "source_id": f"P{i}", "answer": text, "retrieval_score": 0.0}
                  for i, text in enumerate(fixture["echoes"])]
        # Test the weighting law, with equivalence supplied explicitly rather than claiming model accuracy.
        weights = smoothed_weights(claims, [list(range(len(claims)))])
        self.assertAlmostEqual(float(weights.sum()), math.log2(1 + len(claims) * .5))
        self.assertLess(float(weights.sum()), len(claims) * math.log2(1.5))
        single_source = [{**c, "source_id": "P1"} for c in claims]
        self.assertAlmostEqual(float(smoothed_weights(single_source, [list(range(len(claims)))]).sum()), math.log2(1.5))

    def test_complete_link_prevents_similarity_chains(self):
        angles = np.deg2rad([0, 20, 40])
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        claims = [{"answer": s} for s in ("first wording", "second wording", "third wording")]
        clusters, _ = cluster_claims(claims, vectors, .9)
        self.assertEqual(clusters, [[0, 1], [2]])
        claims = [{"answer": s} for s in ("yes", "no", "3.5 minutes", "35 minutes", "A")]
        clusters, _ = cluster_claims(claims, np.ones((5, 1)), .85)
        self.assertNotEqual(answer_key("3.5 minutes"), answer_key("35 minutes"))
        self.assertNotEqual(answer_key("-3.5"), answer_key("3.5"))
        self.assertNotEqual(answer_key("3%"), answer_key("3"))
        self.assertTrue(answer_key("A"))
        self.assertNotEqual(next(i for i, c in enumerate(clusters) if 0 in c),
                            next(i for i, c in enumerate(clusters) if 1 in c))

    def test_noise_uses_cluster_mass_and_temporal_keeps_undated_members(self):
        claims = [{"quote": "in 2000"}, {"quote": "in 2010"}, {"quote": "undated"}]
        groups = [[0, 2], [1]]
        noise = [{"is_conflict": True, "relation": "Noise", "pair": [0, 1]}]
        active, _ = arbitrate(noise, np.array([.2, .7, .2]), groups, .1, claims)
        self.assertEqual(active, [1])
        temporal = [{"is_conflict": True, "relation": "Temporal", "pair": [0, 1],
                     "older": 0, "newer": 1, "date_a": "2000", "date_b": "2010"}]
        active, _ = arbitrate(temporal, np.ones(3), groups, .1, claims)
        self.assertEqual(active, [1, 2])

    def test_low_mass_split_and_shared_mass_information_identity(self):
        labels = np.array([0, 1, 0])
        weights = np.array([1., .001, .5])
        conditions = ("in casual mode", "in ranked mode")
        low_mass = mdl_gain([0, 1], [0], [1], conditions, weights, labels, .1)
        self.assertLess(low_mass["gain"], 0)
        lw, rw = split_weights(weights, [0, 2], [1, 2])
        np.testing.assert_allclose(lw + rw, weights)
        values = mdl_gain([0, 1, 2], [0, 2], [1, 2], conditions, weights, labels, 0)
        self.assertGreaterEqual(values["data_gain_bits"], -1e-12)
        self.assertAlmostEqual(values["parent_data_bits"] - values["left_data_bits"] - values["right_data_bits"],
                               values["data_gain_bits"])

    def test_grounding_includes_noise_and_schemas_have_no_quote_enumerations(self):
        docs = real_example("faitheval/inconsistent/test.jsonl")["evidence"][:2]
        item = {"is_conflict": True, "relation": "Noise", "quote_a": docs[0]["text"][:80],
                "quote_b": "THIS IS NOT A SOURCE SUBSTRING"}
        with self.assertRaisesRegex(StageOutputError, "verbatim"):
            validate_attribution(item, (0, 1), docs)
        self.assertNotIn("enum", ABDUCTION_SCHEMA["properties"]["quote_a"])
        schema = claim_schema(docs, 3)
        self.assertNotIn("enum", schema["properties"][docs[0]["id"]]["items"]["properties"]["quote"])
        item.update(relation="Conditional", condition_a="according to document A", condition_b="according to document B",
                    quote_b=docs[1]["text"][:80])
        with self.assertRaisesRegex(StageOutputError, "Source labels"):
            validate_attribution(item, (0, 1), docs)

    def test_invalid_joint_cluster_preserves_other_valid_relation(self):
        doc = next(d for d in real_example("condambigqa/train.jsonl")["evidence"] if d["id"] == "F2")
        quote = "Matches last only four minutes for a casual and three minutes for a ranked."
        claims = [{**doc, "id": f"C{i+1}", "source_id": doc["id"]} for i in range(3)]
        selected = [{"cluster_id": f"Y{i+1}", "claim_index": i} for i in range(3)]
        data = {"clusters": [{"cluster_id": f"Y{i+1}", "condition": condition,
                              "quote": quote if i < 2 else quote * 5, "date": ""}
                             for i, condition in enumerate(("in casual mode", "in ranked mode", "third context"))],
                "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True,
                               "relation": "Conditional", "reason": "Distinct modes."},
                              {"a": "Y1", "b": "Y3", "is_conflict": True,
                               "relation": "Noise", "reason": "Invalid test cluster."}]}
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual([v["cluster_pair"] for v in accepted], [["Y1", "Y2"]])
        self.assertTrue(any("too long" in v["reason"] for v in rejected))


if __name__ == "__main__":
    unittest.main()
