"""Offline V2 invariants and regressions on native inputs and saved model responses."""

import json
import math
import unittest
from itertools import islice
from pathlib import Path

import numpy as np

from cam_rag.baselines.prompts import answer_contract
from cam_rag.method.abduction import (ABDUCTION_SCHEMA, arbitrate, joint_abduction_prompt,
                                      validate_attribution, validate_joint_abduction)
from cam_rag.method.config import CamConfig, StageOutputError
from cam_rag.method.claims import (claim_prompt, claim_schema, index_sentences,
                                   materialize_claims, split_sentences)
from cam_rag.method.conflicts import answer_key, cluster_claims, smoothed_weights
from cam_rag.method.generation import route, select_evidence, strict_degeneration, tree_prompt
from cam_rag.method.splitting import build_tree, mdl_gain, shannon_data_bits, split_weights
from cam_rag.prompts import build_prompt
from cam_rag.structured import parse_structured
from cam_fixtures import (certify_node, checked_proposal, claim_value, cluster_metadata, grounded_document)

ROOT = Path(__file__).resolve().parents[1]


def real_example(relative, index=0):
    with (ROOT / "data/normalized" / relative).open(encoding="utf-8") as f:
        return json.loads(next(islice(f, index, index + 1)))


class CamMethodTests(unittest.TestCase):
    def test_sentence_ids_restore_real_song_quotes_without_model_transcription(self):
        example = real_example("condambigqa/train.jsonl", 1042)
        docs = [d for d in example["evidence"] if d["id"] in ("F1", "F2", "F5")]
        tables = index_sentences(docs)
        data = {}
        for doc, answer in zip(docs, ("Abel Meeropol and Earl Robinson", "Abel Meeropol", "Earl Robinson")):
            sid, sentence = next((sid, text) for sid, text in tables[doc["id"]].items()
                                 if '"The House I Live In' in text)
            data[doc["id"]] = [claim_value(answer, sentence.replace('"', "'"), [sid])]
        claims, rejected = materialize_claims(data, docs, 0, tables)
        self.assertEqual(rejected, [])
        self.assertEqual(len(claims), 3)
        for claim, doc in zip(claims, docs):
            self.assertEqual(claim["condition"], "")
            self.assertEqual(claim["support_span"], tables[doc["id"]][claim["sentence_ids"][0]])
            self.assertIn(claim["support_span"], doc["text"])
            self.assertNotIn("quote", claim)
        self.assertIn('"The House I Live In"', claims[0]["support_span"])

    def test_sentence_lookup_strips_cross_passage_and_nonexistent_ids(self):
        docs = real_example("condambigqa/train.jsonl", 1042)["evidence"][:2]
        tables = index_sentences(docs)
        first, second = [next(iter(tables[d["id"]])) for d in docs]
        value = {"condition": "", "answer": "Abel Meeropol", "statement": "Meeropol wrote the song.",
                 "satisfies_all_constraints": True, "constraint_violation": ""}
        data = {docs[0]["id"]: [{**value, "sentence_ids": [second, first]}],
                docs[1]["id"]: [{**value, "sentence_ids": [first, "P999-S1"]}]}
        claims, rejected = materialize_claims(data, docs, 0, tables)
        self.assertEqual([c["sentence_ids"] for c in claims], [[first]])
        self.assertEqual(rejected[0]["source_id"], docs[1]["id"])
        self.assertEqual(rejected[0]["gate"], "grounding")
        # IDs are restored in original sentence order, independently of model ordering.
        ids = list(tables[docs[1]["id"]])[:2]
        data[docs[1]["id"]] = [{**value, "sentence_ids": list(reversed(ids))}]
        claims, _ = materialize_claims(data, docs, 0, tables)
        self.assertEqual(claims[-1]["sentence_ids"], ids)
        self.assertEqual(claims[-1]["support_span"], "\n".join(tables[docs[1]["id"]][sid] for sid in ids))

    def test_sentence_splitter_protects_abbreviations_and_keeps_quoted_endings(self):
        text = 'Dr. A. Smith won the U.S. Open by 3.5 points. "He won!" Next result?'
        self.assertEqual(split_sentences(text), [
            'Dr. A. Smith won the U.S. Open by 3.5 points.', '"He won!"', 'Next result?'])
        doc = real_example("condambigqa/train.jsonl", 1042)["evidence"][1]
        sentences = split_sentences(doc["text"])
        self.assertEqual(len(sentences), 2)
        self.assertTrue(sentences[0].endswith('In."'))
        self.assertTrue(sentences[1].startswith("He also wrote"))

    def test_tree_rejects_invalid_claims_before_soft_membership(self):
        doc = next(d for d in real_example("condambigqa/train.jsonl")["evidence"] if d["id"] == "F2")
        unrelated = real_example("condambigqa/train.jsonl", 275)["evidence"][7]
        claims = [{**grounded_document(doc), "id": f"C{i+1}"} for i in range(2)]
        claims += [{**grounded_document(unrelated, 2), "id": "C3", "satisfies_all_constraints": False},
                   {**grounded_document(unrelated, 2), "id": "C4", "sentence_ids": []},
                   {**grounded_document(unrelated, 2), "id": "C5", "support_span": ""}]
        proposal = checked_proposal((0, 1), ("in casual mode", "in ranked mode"), np.eye(2), claims)
        vectors = np.array([[1., 0.], [0., 1.], [1., 1.], [1., 1.], [1., 1.]])
        tree = build_tree(list(range(5)), [proposal], vectors, np.ones(5),
                          np.arange(5), CamConfig(mdl_lambda=0), claims)
        self.assertEqual(tree["indices"], [0, 1])
        self.assertEqual(len(tree["children"]), 2)
        for leaf in tree["children"]:
            self.assertEqual(set(leaf["evidence_ids"]), {claims[i]["source_id"] for i in leaf["indices"]})
            self.assertEqual(leaf["evidence_ids"], ["F2"])
            self.assertTrue(set(leaf["claim_ids"]) <= {"C1", "C2"})

    def test_unsplit_tree_uses_dataset_output_contract(self):
        for source in ("condambigqa/train.jsonl", "faitheval/inconsistent/test.jsonl",
                       "faitheval/counterfactual/test.jsonl", "faitheval/unanswerable/test.jsonl"):
            example = real_example(source)
            docs = example["evidence"][:5]
            branches = [{"node_id": "root", "conditions": [], "evidence_ids": [d["id"] for d in docs]}]
            self.assertTrue(strict_degeneration(branches))
            prompt = tree_prompt(example, docs, branches)
            self.assertEqual(prompt, build_prompt(example, docs, "condition_first"))
            self.assertEqual(tree_prompt(example, docs, branches, [{"answers": ["a", "b"]}]), prompt)

    def test_unsplit_conditionalqa_uses_exact_cf_prompt_even_with_noise(self):
        example = real_example("conditionalqa/dev.jsonl")
        docs = example["evidence"][:5]
        branches = [{"node_id": "root", "conditions": [], "evidence_ids": [d["id"] for d in docs]}]
        self.assertTrue(example["query_context"]["scenario"])
        self.assertTrue(strict_degeneration(branches))
        prompt = tree_prompt(example, docs, branches)
        self.assertIn('"condition_citations":', prompt)
        self.assertIn('"conditions":', prompt)
        self.assertEqual(prompt, build_prompt(example, docs, "condition_first"))
        self.assertNotIn('First field: "reasoning"', prompt)
        noisy = tree_prompt(example, docs, branches, [{"cluster_pair": ["Y1", "Y2"], "answers": ["yes", "no"]}])
        self.assertEqual(noisy, prompt)

    def test_split_tree_preserves_native_contract_and_global_fragment_labels(self):
        for source in ("conditionalqa/train.jsonl", "faitheval/inconsistent/test.jsonl"):
            example = real_example(source)
            docs = example["evidence"][:2]
            branches = [{"node_id": f"leaf{i}", "conditions": ["supported scope"],
                         "evidence_ids": [doc["id"]],
                         "claims": [{"claim_id": f"C{i}", "candidate_answer": "fixture answer",
                                     "source_id": doc["id"], "sentence_ids": [f"P{i+1}-S1"],
                                     "support_span": split_sentences(doc["text"])[0], "condition_support": []}]}
                        for i, doc in enumerate(docs)]
            prompt = tree_prompt(example, docs, branches)
            self.assertFalse(strict_degeneration(branches))
            self.assertIn(answer_contract(example), prompt)
            self.assertIn("Evidence pool", prompt)
            self.assertIn("[P2]", prompt)
            self.assertNotIn('"support_spans"', prompt)
            for i, doc in enumerate(docs, 1):
                self.assertEqual(prompt.count(f"Fragment {i} - [P{i}] {doc['title']}:\n{doc['text']}"), 1)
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
        paths = json.loads(prompt.split("Claim index (conditions, candidate answers and original supporting sentences):\n", 1)[1]
                           .split("\nUse this Claim index", 1)[0])
        self.assertEqual(paths[0]["claims"], [])
        self.assertEqual(paths[1]["claims"], [])
        self.assertEqual(paths[1]["conditions"], ["in ranked mode"])
        for i, doc in enumerate(docs, 1):
            self.assertIn(f"Fragment {i} - [P{i}] {doc['title']}", prompt)
            self.assertEqual(prompt.count(doc["text"]), 1)
        self.assertIn("corresponding Fragment i label", prompt)

    def test_passage_citations_only_resolve_explicit_pool_aliases(self):
        example = real_example("condambigqa/train.jsonl")
        docs = example["evidence"][:2]
        raw = '{"conditions":[{"condition":"scope","answer":"answer","citations":["P1","[P2]","P3"]}]}'
        aliases = {"P1": "Fragment 1", "[P2]": "Fragment 2"}
        parsed, _ = parse_structured(raw, docs, "condambigqa", "cam_rag", citation_aliases=aliases)
        self.assertEqual(parsed["answers"][0]["evidence_ids"], [docs[0]["id"], docs[1]["id"], "INVALID:P3"])
        strict, _ = parse_structured(raw, docs, "condambigqa", "condition_first")
        self.assertEqual(strict["answers"][0]["evidence_ids"], ["INVALID:P1", "INVALID:[P2]", "INVALID:P3"])

    def test_global_budget_reserves_anchors_then_ranks_by_source_score(self):
        docs = [{**d, "retrieval_score": 1. - i / 20, "source_score": 1. - i / 20}
                for i, d in enumerate(real_example("condambigqa/train.jsonl")["evidence"][:8])]
        # Two weaker claims in one passage must not outrank one stronger claim elsewhere.
        claims = [{**grounded_document(docs[p], p + 1), "id": f"C{i}"}
                  for i, p in enumerate((0, 1, 1, 2, 3, 4, 5, 6, 7))]
        heavy = {"id": "heavy", "conditions": ["first scope"], "indices": [0, 1, 2, 3, 4],
                 "weight": 16., "claim_weights": dict(zip(("C0", "C1", "C2", "C3", "C4"), (5., 3., 3., 4., 1.)))}
        light = {"id": "light", "conditions": ["second scope"], "indices": [5, 6, 7, 8],
                 "weight": 10., "claim_weights": dict(zip(("C5", "C6", "C7", "C8"), (4., 3., 2., 1.)))}
        certify_node(heavy, claims, 0)
        certify_node(light, claims, 5)
        selected, branches = select_evidence([light, heavy], claims, docs, 5)
        self.assertEqual([d["id"] for d in selected], [docs[i]["id"] for i in (0, 1, 2, 3, 4)])
        self.assertEqual([b["node_id"] for b in branches], ["heavy", "light"])
        self.assertEqual(branches[0]["evidence_ids"], [docs[i]["id"] for i in (0, 1, 2, 3)])
        self.assertEqual(branches[1]["evidence_ids"], [docs[4]["id"]])
        selected, _ = select_evidence([light, heavy], claims, docs, 2)
        self.assertEqual([d["id"] for d in selected], [docs[i]["id"] for i in (0, 4)])

    def test_shared_anchors_leave_budget_for_later_rounds_and_never_add_noise(self):
        docs = [{**d, "retrieval_score": 1. - i / 20, "source_score": 1. - i / 20}
                for i, d in enumerate(real_example("condambigqa/train.jsonl")["evidence"][:7])]
        claims = [{**grounded_document(docs[i], i + 1), "id": f"C{i}"}
                  for i in range(6)]
        nodes = [{"id": "heavy", "conditions": ["first scope"], "indices": [0, 1, 2, 3],
                  "weight": 10., "claim_weights": dict(zip(("C0", "C1", "C2", "C3"), (4., 3., 2., 1.)))},
                 {"id": "light", "conditions": ["second scope"], "indices": [0, 4, 5],
                  "weight": 9., "claim_weights": {"C0": 4., "C4": 3., "C5": 2.}}]
        for node in nodes:
            certify_node(node, claims, 0)
        for budget, expected in ((5, (0, 1, 2, 3, 4)), (7, (0, 1, 2, 3, 4, 5))):
            selected, branches = select_evidence(nodes, claims, docs, budget)
            self.assertEqual([d["id"] for d in selected], [docs[i]["id"] for i in expected])
            self.assertTrue(all(docs[0]["id"] in b["evidence_ids"] for b in branches))
            self.assertEqual(branches[1]["evidence_ids"], [docs[i]["id"] for i in (0, 4, 5) if i in expected])

    def test_leaf_count_over_budget_keeps_heaviest_leaves_and_source_score_breaks_ties(self):
        docs = [{**d, "retrieval_score": 1. - i / 20, "source_score": i / 20}
                for i, d in enumerate(real_example("condambigqa/train.jsonl")["evidence"][:7])]
        claims = [{**grounded_document(d, i + 1), "id": f"C{i}"} for i, d in enumerate(docs)]
        nodes = [{"id": f"leaf{i}", "conditions": [f"scope {i}"], "indices": [i],
                  "weight": float(i + 1), "claim_weights": {f"C{i}": float(i + 1)}} for i in range(6)]
        nodes[-1].update(indices=[5, 6], claim_weights={"C5": 3., "C6": 3.})
        for node in nodes:
            certify_node(node, claims, node["indices"][-1])
        selected, branches = select_evidence(nodes, claims, docs, 5)
        self.assertEqual([b["node_id"] for b in branches], ["leaf5", "leaf4", "leaf3", "leaf2", "leaf1"])
        self.assertEqual([d["id"] for d in selected], [docs[i]["id"] for i in (1, 2, 3, 4, 6)])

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
        table = index_sentences([doc])[doc["id"]]
        sid = next(sid for sid, sentence in table.items() if quote in sentence)
        claims, rejected = materialize_claims({"F2": [
            claim_value(answer, statement, [sid], condition)
            for answer, statement, condition in (
                ("four minutes", "A casual match lasts four minutes.", "casual matches"),
                ("three minutes", "A ranked match lasts three minutes.", "ranked matches"))]}, [doc], 0)
        self.assertEqual(rejected, [])
        # Deliberately identical vectors: distinct quantities must remain distinct.
        clusters, labels = cluster_claims(claims, np.ones((2, 1)), .85)
        self.assertEqual(clusters, [[0], [1]])
        self.assertEqual(labels.tolist(), [0, 1])
        self.assertEqual([c["source_id"] for c in claims], ["F2", "F2"])
        self.assertEqual([c["condition"] for c in claims], ["casual matches", "ranked matches"])

    def test_same_answer_and_sentence_keep_local_conditions_without_changing_clustering(self):
        doc = next(d for d in real_example("condambigqa/train.jsonl")["evidence"] if d["id"] == "F2")
        sid, sentence = next((sid, text) for sid, text in index_sentences([doc])["F2"].items()
                             if "four minutes for a casual" in text)
        values = [claim_value("four minutes", "A casual match lasts four minutes.", [sid], condition)
                  for condition in ("casual", "casual matches", "casual")]
        claims, rejected = materialize_claims({"F2": values}, [doc], 0)
        self.assertEqual(rejected, [])
        self.assertEqual([c["condition"] for c in claims], ["casual", "casual matches"])
        self.assertEqual([c["support_span"] for c in claims], [sentence, sentence])
        clusters, labels = cluster_claims(claims, np.ones((2, 1)), .85)
        self.assertEqual(clusters, [[0, 1]])
        self.assertEqual(labels.tolist(), [0, 0])
        # Missing/non-string conditions violate the new schema; empty strings remain legal.
        del values[0]["condition"]
        values[1]["condition"] = None
        claims, rejected = materialize_claims({"F2": values[:2]}, [doc], 0)
        self.assertEqual(claims, [])
        self.assertEqual([r["gate"] for r in rejected], ["claim_schema", "claim_schema"])

    def test_same_answer_nonanchor_with_unclear_scope_remains_residual(self):
        docs = [grounded_document(d, i + 1)
                for i, d in enumerate(real_example("condambigqa/train.jsonl")["evidence"][:3])]
        weights = np.ones(3)
        labels = np.array([0, 1, 0])
        vectors = np.array([[1., 0.], [0., 1.], [0.7, 0.7]])
        proposal = checked_proposal((0, 1), ("in casual mode", "in ranked mode"), np.eye(2), docs)
        settings = CamConfig(mdl_lambda=0, max_depth=1)
        tree = build_tree([0, 1, 2], [proposal], vectors, weights, labels, settings, docs)
        self.assertEqual([n["indices"] for n in tree["children"]], [[0], [1]])
        self.assertEqual(tree["residual_indices"], [2])
        self.assertAlmostEqual(sum(n["weight"] for n in tree["children"]) + tree["residual_weight"], tree["weight"])
        self.assertEqual(tree["children"][0]["claim_weights"], {docs[0]["id"]: 1.})
        self.assertEqual(tree["children"][1]["claim_weights"], {docs[1]["id"]: 1.})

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
        docs = [grounded_document(d, i + 1) for i, d in enumerate(example["evidence"][:2])]
        self.assertEqual(len(docs), 2)
        weights = np.array([1., 1.])
        labels = np.array([0, 1])
        vectors = np.eye(2)
        conditions = ("condition A", "condition B")
        values = mdl_gain([0, 1], [[0], [1]], conditions, weights, labels, 0)
        self.assertAlmostEqual(values["gain"], 2.)
        self.assertAlmostEqual(values["model_bits"], math.log2(5) + 1)
        proposal = checked_proposal((0, 1), conditions, vectors, docs)
        settings = CamConfig.load(ROOT / "configs/cam_rag.json")
        tree = build_tree([0, 1], [proposal], vectors, weights, labels, settings, docs)
        self.assertEqual([n["indices"] for n in tree["children"]], [[0], [1]])
        self.assertEqual(sum(n["weight"] for n in tree["children"]), tree["weight"])
        strict = CamConfig(**{**settings.__dict__, "mdl_lambda": 10})
        rejected = build_tree([0, 1], [proposal], vectors, weights, labels, strict, docs)
        self.assertEqual(rejected["stop_reason"], "no_positive_mdl_gain")
        self.assertEqual(shannon_data_bits([0], weights, labels), 0)
        self.assertEqual(shannon_data_bits([], weights, labels), 0)

    def test_grounding_uses_ids_and_ignores_model_copied_quotes(self):
        docs = [grounded_document(d) for d in real_example("faitheval/inconsistent/test.jsonl")["evidence"][:2]]
        item = {
                "is_conflict": True, "relation": "Conditional", "condition_a": "first condition", "condition_b": "second condition",
                "claim_id_a": docs[0]["id"], "claim_id_b": docs[1]["id"],
                "quote_a": "THIS IS NOT IN THE SOURCE"}
        self.assertEqual(validate_attribution(item, (0, 1), docs)["pair"], [0, 1])
        self.assertEqual(validate_attribution(item, (0, 1), docs)["quote_a"], docs[0]["support_span"])
        item["claim_id_a"] = "C999"
        with self.assertRaisesRegex(StageOutputError, "representative"):
            validate_attribution(item, (0, 1), docs)

    def test_noise_ties_and_non_conflicts_keep_both_clusters(self):
        groups = [[0], [1]]
        noise = {"is_conflict": True, "relation": "Noise", "pair": [0, 1]}
        active, excluded = arbitrate([noise], np.ones(2), groups, .1)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])
        active, excluded = arbitrate([{**noise, "is_conflict": False}], np.array([.1, .9]), groups, .1)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])

    def test_year_and_version_conditions_remain_available_for_mdl_splitting(self):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            example = next(r for r in map(json.loads, source) if r["id"] == "condambigqa:2k:train:209")
        docs = [grounded_document(next(d for d in example["evidence"] if d["id"] == pid), i + 1)
                for i, pid in enumerate(("F3", "F14"))]
        quotes = ("Starring Emma Watson and Dan Stevens as the eponymous Belle and the Beast",
                  "Josh Groban was cast as the Beast")
        conditions = ("in the 2017 film", "in the 2022 special")
        for doc, year in zip(docs, ("2017", "2022")):
            self.assertIn(year, doc["title"] + doc["text"])
        attribution = validate_attribution({
                                           "is_conflict": True, "relation": "Conditional",
                                           "condition_a": conditions[0], "condition_b": conditions[1],
                                           "claim_id_a": docs[0]["id"], "claim_id_b": docs[1]["id"],
                                           "reason": "Different source-supported versions."}, (0, 1), docs)
        weights = np.array([.9, .4])
        active, excluded = arbitrate([attribution], weights, [[0], [1]], .1)
        self.assertEqual(active, [0, 1])
        self.assertEqual(excluded, [])
        claims = [{**grounded_document(doc, i + 1), "id": f"C{i+1}"}
                  for i, doc in enumerate(docs)]
        tree = build_tree(active, [checked_proposal((0, 1), conditions, np.eye(2), claims)], np.eye(2),
                          weights, np.array([0, 1]), CamConfig(mdl_lambda=0, max_depth=1), claims)
        self.assertEqual([n["conditions"] for n in tree["children"]], [[conditions[0]], [conditions[1]]])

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

    def test_noise_arbitration_uses_cluster_mass(self):
        groups = [[0, 2], [1]]
        noise = [{"is_conflict": True, "relation": "Noise", "pair": [0, 1],
                  "reason": "Conflicting source facts."}]
        active, excluded = arbitrate(noise, np.array([.2, .7, .2]), groups, .1)
        self.assertEqual(active, [1])
        self.assertEqual([r["index"] for r in excluded], [0, 2])
        self.assertTrue(all(r["reason"] == "lower_reliability_noise" for r in excluded))

    def test_low_mass_split_and_exclusive_mass_information_identity(self):
        labels = np.array([0, 1, 0])
        weights = np.array([1., .001, .5])
        conditions = ("in casual mode", "in ranked mode")
        low_mass = mdl_gain([0, 1], [[0], [1]], conditions, weights, labels, .1)
        self.assertLess(low_mass["gain"], 0)
        lw, rw = split_weights(weights, [[0, 2], [1]])
        np.testing.assert_allclose(lw + rw, weights)
        values = mdl_gain([0, 1, 2], [[0, 2], [1]], conditions, weights, labels, 0)
        self.assertGreaterEqual(values["data_gain_bits"], -1e-12)
        self.assertAlmostEqual(values["parent_data_bits"] - sum(values["child_data_bits"]),
                               values["data_gain_bits"])

    def test_grounding_includes_noise_and_claim_schema_only_requests_sentence_ids(self):
        docs = [grounded_document(d) for d in real_example("faitheval/inconsistent/test.jsonl")["evidence"][:2]]
        item = {"is_conflict": True, "relation": "Noise",
                "claim_id_a": docs[0]["id"], "claim_id_b": docs[1]["id"]}
        self.assertEqual(validate_attribution(item, (0, 1), docs)["quote_b"], docs[1]["support_span"])
        self.assertNotIn("quote_a", ABDUCTION_SCHEMA["properties"])
        schema = claim_schema(docs, 3)
        properties = schema["properties"][docs[0]["id"]]["items"]["properties"]
        self.assertNotIn("quote", properties)
        self.assertNotIn("support_span", properties)
        self.assertEqual(properties["sentence_ids"]["maxItems"], 2)
        self.assertEqual(properties["satisfies_all_constraints"]["type"], "boolean")
        item.update(relation="Conditional",
                    condition_a="according to document A", condition_b="according to document B")
        with self.assertRaisesRegex(StageOutputError, "Source labels"):
            validate_attribution(item, (0, 1), docs)

    def test_invalid_joint_cluster_preserves_other_valid_relation(self):
        doc = next(d for d in real_example("condambigqa/train.jsonl")["evidence"] if d["id"] == "F2")
        quote = "Matches last only four minutes for a casual and three minutes for a ranked."
        claims = [{**grounded_document(doc), "id": f"C{i+1}"} for i in range(3)]
        selected = [{"cluster_id": f"Y{i+1}", "claim_index": i} for i in range(3)]
        data = {"clusters": [cluster_metadata(f"Y{i+1}", f"C{i+1}" if i < 2 else "C999", condition)
                             for i, condition in enumerate(("in casual mode", "in ranked mode", "third context"))],
                "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True,
                               "relation": "Conditional", "reason": "Distinct modes."},
                              {"a": "Y1", "b": "Y3", "is_conflict": True,
                               "relation": "Noise", "reason": "Invalid test cluster."}]}
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual([v["cluster_pair"] for v in accepted], [["Y1", "Y2"]])
        self.assertTrue(any("representative" in v["reason"] for v in rejected))

    def test_joint_binary_protocol_rejects_legacy_relation_and_date_fields(self):
        example = real_example("condambigqa/train.jsonl")
        doc = next(d for d in example["evidence"] if d["id"] == "F2")
        quote = "Matches last only four minutes for a casual and three minutes for a ranked."
        claims = [{**grounded_document(doc), "id": f"C{i+1}", "answer": answer,
                   "statement": quote} for i, answer in enumerate(("four minutes", "three minutes"))]
        selected = [{"cluster_id": f"Y{i+1}", "claim_index": i, "weight": 1.} for i in range(2)]
        data = {"clusters": [cluster_metadata(f"Y{i+1}", f"C{i+1}", condition)
                             for i, condition in enumerate(("in casual mode", "in ranked mode"))],
                "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True,
                               "relation": "Conditional", "reason": "Different modes."}]}
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected, [])
        self.assertEqual(ABDUCTION_SCHEMA["properties"]["relation"]["enum"], ["Conditional", "Noise"])
        prompt = joint_abduction_prompt(example["query"], selected, claims)
        self.assertLess(prompt.index("HARD RULE 1"), prompt.index("Candidate clusters"))
        self.assertIn("including first/last", prompt)
        self.assertIn("splitting is forbidden", prompt)
        self.assertIn("Generic few-shot", prompt)
        self.assertIn("Ada versus Cara/Dana is illegal", prompt)
        self.assertIn("Choose relation from Conditional or Noise", prompt)
        self.assertNotIn("Temporal", prompt)
        data["relations"][0]["relation"] = "Temporal"
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual(accepted, [])
        self.assertEqual(len(rejected), 1)
        with self.assertRaisesRegex(StageOutputError, "Conditional or Noise"):
            validate_attribution({"is_conflict": True, "relation": "Temporal"}, (0, 1), claims)
        data["relations"][0]["relation"] = "Conditional"
        data["clusters"][0]["date"] = "2020"
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual(accepted, [])
        self.assertTrue(any("Additional properties" in r["reason"] for r in rejected))


if __name__ == "__main__":
    unittest.main()
