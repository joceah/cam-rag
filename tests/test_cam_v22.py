"""V2.2 arithmetic and evidence transport on native passages, without model inference."""

import copy
import json
import math
import unittest
from itertools import islice
from pathlib import Path

import numpy as np

from cam_rag.method.abduction import arbitrate, validate_joint_abduction
from cam_rag.method.claims import index_sentences, materialize_claims, split_sentences
from cam_rag.method.config import CamConfig
from cam_rag.method.generation import select_evidence, tree_prompt
from cam_rag.method.splitting import build_tree, conditional_proposals, mdl_gain, residual_nodes
from cam_fixtures import claim_value, cluster_metadata, extraction_output, query_frame

ROOT = Path(__file__).resolve().parents[1]


def native_example(index):
    with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
        return json.loads(next(islice(source, index, index + 1)))


def cindy_fixture():
    example = native_example(210)
    by_id = {doc["id"]: doc for doc in example["evidence"]}
    documents = [{**by_id[pid], "retrieval_score": score, "source_score": score} for pid, score in
                 zip(("F1", "F2", "F11", "F7"), (.1, .2, .9, .8))]
    answers = ("Taylor Momsen", "Arianna Afsar", "Kayley Stallings and Issadora Ava Tulalian", "Amelia Minto")
    conditions = ("2000 live-action film", "2001 musical production", "2009 musical production", "2020 TV adaptation")
    tables, data = index_sentences(documents), {}
    for doc, answer, condition in zip(documents, answers, conditions):
        table = tables[doc["id"]]
        # The 2001 source resolves 'she' through the title; the body still supplies the actual role fact.
        answer_ids = [sid for sid, text in table.items() if answer in text or (doc["id"] == "F2" and "Cindy Lou Who" in text)]
        scope_ids = [sid for sid, text in table.items() if condition[:4] in text]
        ids = list(dict.fromkeys([*scope_ids, *answer_ids]))
        data[doc["id"]] = [claim_value(answer, " ".join(table[sid] for sid in answer_ids)[:320], ids,
            [{"dimension": "adaptation", "value": condition, "sentence_ids": scope_ids}])]
    frame = query_frame("Cindy Lou Who in How the Grinch Stole Christmas", "performer", ["adaptation"])
    claims, rejected = materialize_claims(extraction_output(data, frame), documents, 0, tables)
    if rejected:
        raise AssertionError(rejected)
    return example, documents, claims, conditions


def joint_pair(claims, conditions, anchors=(0, 1)):
    selected = [{"cluster_id": f"Y{i+1}", "claim_index": i} for i in anchors]
    data = {"clusters": [cluster_metadata(f"Y{i+1}", claims[i]["id"], conditions[i],
                                         claims[i]["local_scope"][0]["sentence_ids"], "adaptation") for i in anchors],
            "relations": [{"a": selected[0]["cluster_id"], "b": selected[1]["cluster_id"], "is_conflict": True,
                           "relation": "Conditional", "reason_type": "conditional_coexistence", "reason": "Different adaptations"}]}
    return selected, data


class CamV22Tests(unittest.TestCase):
    def test_residual_uses_parent_distribution_even_when_its_own_entropy_is_zero(self):
        weights, labels = np.ones(8), np.repeat(np.arange(4), 2)
        values = mdl_gain(list(range(8)), [[0, 1], [2, 3]], ("film", "stage"), weights, labels, .1)
        self.assertEqual(values["parent_data_bits"], 16.)
        self.assertEqual(values["residual_data_bits"], 8.)
        self.assertEqual(values["data_gain_bits"], 8.)
        self.assertEqual(sum(values["child_weights"]) + values["residual_weight"], values["parent_weight"])
        self.assertEqual(values["coverage"], .5)
        pure = mdl_gain(list(range(8)), [[0, 1, 2, 3], [4, 5]], ("film", "stage"), weights, labels, 0)
        self.assertEqual(pure["residual_indices"], [6, 7])
        self.assertEqual(pure["residual_data_bits"], 4.)  # H(residual)=0 would incorrectly make this free.
        empty = mdl_gain([], [[], []], ("film", "stage"), weights, labels, 0)
        self.assertEqual(empty["residual_data_bits"], 0.)

    def test_weighted_residual_mdl_equals_sum_of_child_kl_terms(self):
        weights = np.array([.2, .3, .5, .7, .9, 1.1])
        labels, groups = np.array([0, 1, 2, 0, 1, 2]), [[0, 3], [1]]
        values = mdl_gain(list(range(6)), groups, ("film", "stage"), weights, labels, .1)
        parent_mass = {label: float(weights[labels == label].sum()) for label in set(labels)}
        kl_bits = 0.
        for group in groups:
            total = float(weights[group].sum())
            for label in set(labels[group]):
                mass = sum(float(weights[i]) for i in group if labels[i] == label)
                kl_bits += mass * math.log2((mass / total) / (parent_mass[label] / weights.sum()))
        self.assertAlmostEqual(values["data_gain_bits"], kl_bits)
        self.assertGreaterEqual(values["residual_data_bits"], 0.)
        self.assertAlmostEqual(values["gain"], kl_bits - values["penalty_bits"])
        with self.assertRaises(ValueError):
            mdl_gain(list(range(6)), [[0], [0, 1]], ("film", "stage"), weights, labels, .1)

    def test_true_constraint_flag_cannot_override_invalid_or_uncertain_in_call_check(self):
        _, documents, claims, _ = cindy_fixture()
        claim = claims[0]
        for status in ("invalid", "uncertain"):
            value = claim_value(claim["answer"], claim["statement"], claim["sentence_ids"])
            value["validation_status"] = status
            accepted, rejected = materialize_claims(extraction_output({documents[0]["id"]: [value]}, claim["query_frame"]),
                                                     documents[:1], 0, {claim["source_id"]: claim["sentence_table"]})
            self.assertEqual(accepted, [])
            self.assertEqual(rejected[0]["gate"], "A")

    def test_scope_sentence_ids_are_strictly_passage_local(self):
        _, documents, claims, _ = cindy_fixture()
        claim = claims[0]
        value = claim_value(claim["answer"], claim["statement"], claim["sentence_ids"],
                            [{"dimension": "adaptation", "value": "2000 live-action film",
                              "sentence_ids": [claim["sentence_ids"][0], claims[1]["sentence_ids"][0]]}])
        accepted, rejected = materialize_claims(extraction_output({documents[0]["id"]: [value]}, claim["query_frame"]),
                                                 documents[:1], 0, {claim["source_id"]: claim["sentence_table"]})
        self.assertEqual(accepted, [])
        self.assertEqual(rejected[0]["gate"], "grounding")

    def test_joint_gate_rejects_equivalent_bound_mixed_or_ungrounded_conditions(self):
        _, _, claims, conditions = cindy_fixture()
        selected, original = joint_pair(claims, conditions)
        accepted, rejected = validate_joint_abduction(original, selected, claims)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected, [])
        for issue in ("equivalent", "bound", "mixed", "unknown_sentence", "wrong_reason"):
            data, inputs = copy.deepcopy(original), copy.deepcopy(claims)
            if issue == "equivalent":
                data["clusters"][0].update(condition="first production")
                data["clusters"][1].update(condition="inaugural production")
                for cluster in data["clusters"]:
                    cluster["scope"]["value"] = "first production"
            elif issue == "bound":
                for claim in inputs:
                    claim["query_frame"]["explicit_constraints"] = [{"dimension": "adaptation", "value": "2000 film"}]
            elif issue == "mixed":
                inputs[1]["query_frame"]["unspecified_dimensions"].append("location")
                data["clusters"][1]["scope"]["dimension"] = "location"
            elif issue == "unknown_sentence":
                data["clusters"][0]["scope"]["sentence_ids"].append("P999-S1")
            else:
                data["relations"][0]["reason_type"] = "compatible_answers"
            accepted, rejected = validate_joint_abduction(data, selected, inputs)
            self.assertEqual(accepted, [], issue)
            self.assertTrue(rejected, issue)

    def test_scope_veto_removes_one_claim_not_its_answer_cluster(self):
        _, _, claims, conditions = cindy_fixture()
        selected, data = joint_pair(claims, conditions)
        data["clusters"][0]["claim_status"] = "invalid"
        data["relations"][0].update(relation="Noise", is_conflict=False, reason_type="scope_violation")
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual(rejected, [])
        active, excluded = arbitrate(accepted, np.ones(4), [[0, 2], [1], [3]], .1, claims)
        self.assertEqual(active, [1, 2, 3])
        self.assertEqual([item["index"] for item in excluded], [0])
        data["clusters"][0]["claim_status"] = "valid"
        data["relations"][0].update(is_conflict=True, reason_type="same_scope_conflict")
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        active, excluded = arbitrate(accepted, np.array([1., .1, 1., 1.]), [[0, 2], [1], [3]], .1,
                                     claims, preserve_conflicts=True)
        self.assertEqual(active, [0, 1, 2, 3])
        self.assertEqual(excluded, [])

    def test_rejected_condition_keeps_valid_claims_but_uncertain_facts_do_not_enter_tree(self):
        _, _, claims, conditions = cindy_fixture()
        selected, data = joint_pair(claims, conditions)
        data["relations"][0].update(relation="Noise", is_conflict=False, reason_type="insufficient_evidence")
        accepted, rejected = validate_joint_abduction(data, selected, claims)
        self.assertEqual(rejected, [])
        active, _ = arbitrate(accepted, np.ones(4), [[0], [1], [2], [3]], .1, claims)
        self.assertEqual(active, [0, 1, 2, 3])
        data["clusters"][0]["claim_status"] = "uncertain"
        accepted, _ = validate_joint_abduction(data, selected, claims)
        active, excluded = arbitrate(accepted, np.ones(4), [[0], [1], [2], [3]], .1, claims)
        self.assertEqual(active, [1, 2, 3])
        self.assertEqual(excluded[0]["reason"], "uncertain_claim")

    def test_anchors_survive_lower_relevance_and_legal_residual_competes_for_budget(self):
        example, documents, claims, conditions = cindy_fixture()
        selected_clusters, data = joint_pair(claims, conditions)
        attrs, rejected = validate_joint_abduction(data, selected_clusters, claims)
        self.assertEqual(rejected, [])
        proposals = conditional_proposals(attrs, range(4), lambda texts: np.eye(2))
        # Deliberately misleading vectors cannot assign the other adaptations without scope support.
        vectors = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        tree = build_tree(list(range(4)), proposals, vectors, np.ones(4), np.arange(4), CamConfig(), claims)
        self.assertEqual(tree["residual_indices"], [2, 3])
        selection = {}
        selected, branches = select_evidence(tree["children"], claims, documents, 3, residual_nodes(tree), selection)
        self.assertEqual([doc["id"] for doc in selected], ["F1", "F2", "F11"])
        self.assertEqual(selection["residual_claims"][0]["claims"][0]["candidate_answer"], claims[2]["answer"])
        prompt = tree_prompt(example, selected, branches, residual_claims=selection["residual_claims"])
        self.assertIn("Residual Claim index", prompt)
        self.assertNotIn(claims[3]["answer"], prompt)
        for document in selected:
            self.assertIn(document["text"], prompt)
        for container in [*branches, *selection["residual_claims"]]:
            for claim in container["claims"]:
                original = next(d for d in selected if d["id"] == claim["source_id"])
                self.assertTrue(all(line in split_sentences(original["text"]) for line in claim["support_span"].split("\n")))
        limited = {}
        selected, branches = select_evidence(tree["children"], claims, documents, 1, selection_trace=limited)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(branches), 1)
        self.assertEqual(len(limited["uncovered_branches"]), 1)

    def test_incomplete_ancestor_path_is_not_presented_as_a_valid_branch(self):
        _, documents, claims, conditions = cindy_fixture()
        selected, data = joint_pair(claims, conditions)
        attrs, _ = validate_joint_abduction(data, selected, claims)
        proposals = conditional_proposals(attrs, range(4), lambda texts: np.eye(2))
        tree = build_tree(list(range(4)), proposals, np.ones((4, 2)), np.ones(4), np.arange(4), CamConfig(), claims)
        branch = tree["children"][0]
        branch["conditions"].append("unsupported ancestor")
        branch["condition_scopes"].append({"dimension": "period", "value": "unsupported ancestor"})
        selection = {}
        selected, branches = select_evidence(tree["children"], claims, documents, 5, selection_trace=selection)
        self.assertEqual(len(branches), 1)
        self.assertEqual(selection["uncovered_branches"][0]["reason"], "no_complete_path_anchor")
        self.assertNotIn("F1", [doc["id"] for doc in selected])


if __name__ == "__main__":
    unittest.main()
