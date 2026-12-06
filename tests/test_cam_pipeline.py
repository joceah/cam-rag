"""Offline protocol tests: scripted stages over native text, no model/network calls.

These check orchestration, not embedding quality or LLM accuracy.
"""

import json
import unittest
from itertools import combinations, islice
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cam_rag.baselines.prompts import answer_contract
from cam_rag.evaluate import score
from cam_rag.method.config import CamConfig
from cam_rag.method import PROMPT_VERSIONS
from cam_rag.method.claims import index_sentences
from cam_rag.method.pipeline import CamPipeline
from cam_rag.prompts import build_prompt
from cam_fixtures import (GAME_FRAME, certify_node, claim_value, cluster_metadata, extraction_output,
                          grounded_document, query_frame)

ROOT = Path(__file__).resolve().parents[1]
QUOTE = "Matches last only four minutes for a casual and three minutes for a ranked."


def claim_output(answer, statement, sentence_ids):
    return claim_value(answer, statement, sentence_ids)


class OfflineRetriever:
    def __init__(self, documents):
        self.documents = [{**d, "retrieval_score": .5} for d in documents]

    def candidate_pool(self, query, evidence, pool_size):
        return self.documents[:pool_size], None

    def encode_texts(self, texts):
        # Identical unit vectors intentionally stress numeric cluster guards and anchors.
        return np.ones((len(texts), 1))


class ScriptedClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, prompt, max_tokens, json_schema=None):
        self.calls.append({"prompt": prompt, "schema": json_schema, "max_tokens": max_tokens})
        attempt = {"text": json.dumps(next(self.outputs)), "finish_reason": "stop",
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                   "frequency_penalty": 0.0}
        return {**attempt, "request_count": 1, "attempts": [attempt]}


class CamPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            cls.example = json.loads(next(source))
        cls.doc = next(d for d in cls.example["evidence"] if d["id"] == "F2")
        if QUOTE not in cls.doc["text"]:
            raise AssertionError("Native source span changed")
        cls.sentence_id = next(sid for sid, text in index_sentences([cls.doc])["F2"].items() if QUOTE in text)

    def extraction(self):
        return {"F2": [claim_output(answer, statement, [self.sentence_id]) for answer, statement in (
            ("four minutes", "A casual match lasts four minutes."),
            ("three minutes", "A ranked match lasts three minutes."))]}

    def attribution(self, relation="Conditional"):
        return {"clusters": [
                    cluster_metadata("Y1", "C1", "in casual mode" if relation == "Conditional" else "", [self.sentence_id], "mode"),
                    cluster_metadata("Y2", "C2", "in ranked mode" if relation == "Conditional" else "", [self.sentence_id], "mode")],
                "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True, "relation": relation,
                               "reason_type": "conditional_coexistence" if relation == "Conditional" else "same_scope_conflict",
                               "reason": "Offline fixture."}]}

    def test_wimbledon_constraint_gate_filters_before_clustering_and_records_reasons(self):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(islice(source, 275, 276)))
        by_id = {d["id"]: d for d in example["evidence"]}
        docs = [by_id[pid] for pid in ("F5", "F17", "F1")]
        self.assertIn("Australian", docs[0]["text"])
        self.assertIn("2021 US Open", docs[1]["text"])
        tables = index_sentences(docs)
        for check in (False, None, "false"):
            with self.subTest(constraint_check=check):
                data = {d["id"]: [] for d in docs}
                for doc, answer, phrase, violation in (
                        (docs[0], "Ashleigh Barty", "She became the first Australian", "Violates British nationality."),
                        (docs[1], "Emma Raducanu", "who won the 2021 US Open", "US Open violates Wimbledon event."),
                        (docs[2], "Virginia Wade", "last British woman", "")):
                    sid, sentence = next((sid, text) for sid, text in tables[doc["id"]].items() if phrase in text)
                    value = claim_output(answer, sentence, [sid])
                    if violation:
                        value["constraint_violation"] = violation
                        if check is None:
                            del value["satisfies_all_constraints"]
                        else:
                            value["satisfies_all_constraints"] = check
                    data[doc["id"]].append(value)
                frame = query_frame("last British woman at Wimbledon", "tournament winner", ["discipline"])
                client = ScriptedClient([extraction_output(data, frame), {"conditions": []}])
                result = CamPipeline(OfflineRetriever(docs), client, CamConfig(), 1, 20).run(example)
                trace = result["cam_trace"]
                self.assertEqual(trace["status"], "complete")
                self.assertEqual(trace["constraint_filtered_count"], 2)
                self.assertEqual([c["answer"] for c in trace["claims"]], ["Virginia Wade"])
                self.assertEqual([r["gate"] for r in trace["rejected_claims"]], ["A", "A"])
                self.assertTrue(all(r["reason"] for r in trace["rejected_claims"]))
                self.assertTrue(trace["abduction_skipped"])
                self.assertEqual(trace["tree"]["evidence_ids"], ["F1"])
                self.assertEqual(result["evidence_ids"], ["F5"])
                self.assertEqual(client.calls[-1]["prompt"], build_prompt(
                    example, OfflineRetriever(docs).documents[:1], "condition_first"))
                self.assertEqual(len(client.calls), 2)

    def test_sentence_ids_remain_unique_across_extraction_batches(self):
        docs = self.example["evidence"][:2]
        tables = index_sentences(docs)
        outputs = [extraction_output({doc["id"]: [claim_output("same answer", doc["text"][:80],
                                             [next(iter(tables[doc["id"]]))])]}, GAME_FRAME) for doc in docs]
        client = ScriptedClient([*outputs, {"conditions": []}])
        result = CamPipeline(OfflineRetriever(docs), client, CamConfig(claim_batch_size=1), 2, 20).run(self.example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertEqual([c["sentence_ids"] for c in result["cam_trace"]["claims"]], [["P1-S1"], ["P2-S1"]])
        self.assertIn("[P2-S1]", client.calls[1]["prompt"])
        self.assertNotIn("[P1-S1]", client.calls[1]["prompt"])

    def test_unsplit_generation_restores_original_topk_despite_f7_claim(self):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(islice(source, 5, 6)))
        docs = example["evidence"][:8]
        tables = index_sentences(docs)
        sid, sentence = next((sid, text) for sid, text in tables["F7"].items()
                             if "It debuted on October 11, 2011" in text)
        extraction = {doc["id"]: [] for doc in docs}
        extraction["F7"] = [claim_output("October 11, 2011", sentence, [sid])]
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
        result = CamPipeline(OfflineRetriever(docs), client, CamConfig(), 5, 20).run(example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertTrue(trace["strict_degeneration"])
        self.assertEqual(result["evidence_ids"], ["F1", "F2", "F3", "F4", "F5"])
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(
            example, OfflineRetriever(docs).documents[:5], "condition_first"))
        self.assertEqual(trace["tree"]["evidence_ids"], ["F7"])
        self.assertEqual(len(trace["branches"][0]["evidence_ids"]), 5)
        self.assertEqual(trace["claims"][0]["support_span"], sentence)

    def test_one_cluster_pair_two_shared_passage_leaves_one_final_call(self):
        retriever = OfflineRetriever([self.doc])
        answer = {"conditions": [{"condition": "in casual mode", "answer": "four minutes", "citations": ["P1"]}]}
        client = ScriptedClient([extraction_output(self.extraction(), GAME_FRAME), self.attribution(), answer])
        pipeline = CamPipeline(retriever, client, CamConfig(), 5, 20)
        result = pipeline.run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["prompt_versions"], PROMPT_VERSIONS)
        self.assertEqual(trace["conflict_pairs_total"], 1)
        self.assertEqual(trace["tree_leaf_count"], 2)
        self.assertEqual(len(client.calls), 3)
        self.assertIsNotNone(client.calls[0]["schema"])
        self.assertIsNotNone(client.calls[1]["schema"])
        self.assertIsNone(client.calls[2]["schema"])
        self.assertIsNotNone(trace["calls"][1]["validation_schema"])
        self.assertEqual(result["evidence_ids"], ["F2"])
        self.assertEqual(result["prediction"]["answers"][0]["evidence_ids"], ["F2"])
        self.assertTrue(all(n["evidence_ids"] == ["F2"] for n in trace["tree"]["children"]))
        self.assertEqual(len(trace["branches"]), 2)
        self.assertIn('"candidate_answer": "four minutes"', client.calls[-1]["prompt"])
        self.assertEqual(client.calls[-1]["prompt"].count(self.doc["text"]), 1)
        self.assertFalse(trace["strict_degeneration"])
        self.assertEqual(sum(c["stage"] == "tree_generation" for c in trace["calls"]), 1)
        replayed = pipeline.run(self.example, trace)
        self.assertEqual(replayed["cam_trace"]["llm_calls"], 0)
        self.assertEqual(replayed["cam_trace"]["logical_llm_calls"], 3)
        self.assertEqual(replayed["usage"]["total_tokens"], 0)

    def test_joint_three_and_four_way_outputs_make_one_level_trees(self):
        with (ROOT / "data/normalized/condambigqa/train.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(islice(source, 210, 211)))
        by_id = {d["id"]: d for d in example["evidence"]}
        all_docs = [by_id[pid] for pid in ("F1", "F2", "F11", "F7")]
        all_answers = ("Taylor Momsen", "Arianna Afsar", "Kayley Stallings and Issadora Ava Tulalian", "Amelia Minto")
        all_conditions = ("in the 2000 film", "in the 2001 musical", "in the 2009 musical", "in the 2020 TV adaptation")
        for k in (3, 4):
            with self.subTest(k=k):
                docs = all_docs[:k]
                tables = index_sentences(docs)
                extraction = {}
                for doc, answer in zip(docs, all_answers):
                    sid, sentence = next((sid, text) for sid, text in tables[doc["id"]].items() if "Cindy" in text)
                    extraction[doc["id"]] = [claim_output(answer, sentence[:320], [sid])]
                joint = {"clusters": [cluster_metadata(f"Y{i+1}", f"C{i+1}", all_conditions[i],
                                                       extraction[docs[i]["id"]][0]["sentence_ids"], "adaptation")
                                      for i in range(k)],
                         "relations": [{"a": f"Y{a+1}", "b": f"Y{b+1}", "is_conflict": True,
                                        "relation": "Conditional", "reason_type": "conditional_coexistence", "reason": "Different adaptations."}
                                       for a, b in combinations(range(k), 2)]}
                retriever = OfflineRetriever(docs)
                retriever.encode_texts = lambda texts: np.eye(len(texts))
                frame = query_frame("Cindy Lou Who", "performer", ["adaptation"])
                client = ScriptedClient([extraction_output(extraction, frame), joint, {"conditions": []}])
                result = CamPipeline(retriever, client, CamConfig(mdl_lambda=0), 5, 20).run(example)
                trace = result["cam_trace"]
                self.assertEqual(trace["status"], "complete")
                self.assertEqual(len(trace["tree"]["children"]), k)
                self.assertEqual(trace["tree_leaf_count"], k)
                self.assertTrue(all(not child["children"] for child in trace["tree"]["children"]))
                self.assertEqual(len(trace["calls"]), 3)
                self.assertEqual(trace["abduction_format_retries"], 0)
                self.assertEqual(client.calls[1]["schema"]["properties"]["clusters"]["maxItems"], k)
                self.assertEqual(set(result["evidence_ids"]), {d["id"] for d in docs})

    def test_consensus_skips_abduction_and_restores_exact_cf_protocol(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
        retriever = OfflineRetriever([self.doc])
        result = CamPipeline(retriever, client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertTrue(trace["abduction_skipped"])
        self.assertTrue(trace["strict_degeneration"])
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(self.example, retriever.documents, "condition_first"))
        self.assertIsNone(client.calls[-1]["schema"])
        self.assertEqual(client.calls[-1]["max_tokens"], CamConfig().generation_max_tokens)

    def test_noise_cannot_split_and_is_recorded_unresolved(self):
        client = ScriptedClient([extraction_output(self.extraction(), GAME_FRAME), self.attribution("Noise"), {"conditions": []}])
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["tree_leaf_count"], 1)
        self.assertEqual(trace["tree"]["candidate_splits"], [])
        self.assertEqual(trace["unresolved_noise"], [["Y1", "Y2"]])
        self.assertTrue(trace["strict_degeneration"])
        self.assertFalse(trace["unresolved_noise_forwarded"])
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(
            self.example, OfflineRetriever([self.doc]).documents, "condition_first"))

    def test_unsplit_faitheval_noise_keeps_exact_cf_generation(self):
        with (ROOT / "data/normalized/faitheval/inconsistent/test.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(source))
        docs = example["evidence"]
        quotes = [f"{name} picked up the remaining four for £1.3bn." for name in ("Sky", "Hulu")]
        for doc, quote in zip(docs, quotes):
            self.assertIn(quote, doc["text"])
        tables = index_sentences(docs)
        extraction = {doc["id"]: [claim_output(name, quote, [
            next(sid for sid, sentence in tables[doc["id"]].items() if quote in sentence)])]
                      for doc, name, quote in zip(docs, ("Sky", "Hulu"), quotes)}
        joint = {"clusters": [cluster_metadata(key, f"C{i+1}", "", [], "buyer")
                              for i, key in enumerate(("Y1", "Y2"))],
                 "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True, "relation": "Noise",
                                "reason_type": "same_scope_conflict",
                                "reason": "Different purchasers in the same context."}]}
        retriever = OfflineRetriever(docs)
        # Orthogonal answers isolate forwarding from embedding quality in this protocol regression.
        retriever.encode_texts = lambda texts: np.eye(len(texts))
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), joint, {"answer": "conflict"}])
        result = CamPipeline(retriever, client, CamConfig(), 2, 20).run(example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertTrue(trace["strict_degeneration"])
        self.assertEqual(trace["prompt_versions"], PROMPT_VERSIONS)
        self.assertEqual(trace["unresolved_noise"], [["Y1", "Y2"]])
        self.assertFalse(trace["unresolved_noise_forwarded"])
        self.assertEqual(trace["generation_contract"], "condition_first")
        prompt = client.calls[-1]["prompt"]
        self.assertEqual(prompt, build_prompt(example, retriever.documents, "condition_first"))
        self.assertNotIn("Unresolved evidence conflicts", prompt)
        self.assertIn('"conditions":', prompt)
        self.assertEqual(result["prediction"]["final_answer"], "conflict")

    def test_empty_claims_with_real_scenario_restore_original_documents(self):
        with (ROOT / "data/normalized/conditionalqa/dev.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(source))
        self.assertTrue(example["query_context"]["scenario"])
        docs = example["evidence"][:2]
        client = ScriptedClient([extraction_output({d["id"]: [] for d in docs}, GAME_FRAME), {"conditions": []}])
        retriever = OfflineRetriever(docs)
        result = CamPipeline(retriever, client, CamConfig(), 2, 20).run(example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertEqual(result["cam_trace"]["prompt_versions"], PROMPT_VERSIONS)
        self.assertTrue(result["cam_trace"]["strict_degeneration"])
        self.assertEqual(result["evidence_ids"], [d["id"] for d in docs])
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(example, retriever.documents, "condition_first"))
        self.assertEqual(result["cam_trace"]["generation_contract"], "condition_first")
        self.assertFalse(result["cam_trace"]["unresolved_noise_forwarded"])
        self.assertEqual(result["prediction"]["answers"], [])

    def test_conditional_cf_degeneration_preserves_native_scoring(self):
        with (ROOT / "data/normalized/conditionalqa/train.jsonl").open(encoding="utf-8") as source:
            example = next(r for r in map(json.loads, source) if r["id"] == "conditionalqa:v1_0:train:356")
        doc = next(d for d in example["evidence"] if d["id"] == "P10")
        response = {"conditions": [{"condition": "supplied scenario", "answer": "no",
                                    "citations": ["Fragment 1"], "condition_citations": []}]}
        client = ScriptedClient([extraction_output({doc["id"]: []}, GAME_FRAME), response])
        result = CamPipeline(OfflineRetriever([doc]), client, CamConfig(), 1, 20).run(example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        final = result["cam_trace"]["calls"][-1]
        saved = json.loads(final["response"]["text"])
        self.assertEqual(list(saved), ["conditions"])
        self.assertEqual(final["prompt"], build_prompt(example, [doc], "condition_first"))
        self.assertNotIn('First field: "reasoning"', final["prompt"])
        self.assertEqual(result["prediction"]["answers"][0]["condition_evidence_ids"], [])
        self.assertEqual(score(example, result["prediction"])["F1_with_conditions"], 1.0)

    def test_split_evidence_uses_one_global_budget_with_only_routed_claims(self):
        # Native passages isolate pooling from the separately tested arbitration/routing logic.
        docs = self.example["evidence"][:7]
        tables = index_sentences(docs)
        extraction = {d["id"]: [claim_output("same", d["text"][:80], [next(iter(tables[d["id"]]))])]
                      for d in docs if d != docs[2]}
        extraction[docs[0]["id"]].append(claim_output(
            "same", docs[0]["text"][:60], [list(tables[docs[0]["id"]])[1]]))
        extraction[docs[2]["id"]] = []
        # Claims: document 0 has indices 0/1, document 1 has 2, documents 3..6 have 3..6.
        active = [0, 3, 4, 5, 6]
        excluded = [{"index": 1, "by": 0, "reason": "scripted"},
                    {"index": 2, "by": 3, "reason": "scripted"}]
        chosen = {"id": "chosen", "conditions": ["applicable scope"], "indices": [3, 4, 5, 6],
                  "weight": 4., "claim_weights": {f"C{i+1}": 1. for i in (3, 4, 5, 6)},
                  "evidence_ids": [d["id"] for d in docs[3:]], "children": []}
        other = {"id": "other", "conditions": ["other scope"], "indices": [0],
                 "weight": 1., "claim_weights": {"C1": 1.},
                 "evidence_ids": [docs[0]["id"]], "children": []}
        fixture_claims = []
        for p, doc in enumerate(docs, 1):
            for _ in extraction[doc["id"]]:
                fixture_claims.append({**grounded_document(doc, p), "id": f"C{len(fixture_claims)+1}"})
        certify_node(chosen, fixture_claims, 3)
        certify_node(other, fixture_claims, 0)
        tree = {"id": "root", "children": [chosen, other], "residual_indices": []}
        for routed, expected, chosen_indices in (([chosen], (3, 4, 5), (3, 4, 5)),
                                                  ([chosen, other], (0, 3, 4), (3, 4))):
            with self.subTest(routed=[node["id"] for node in routed]):
                client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
                with patch("cam_rag.method.pipeline.arbitrate", return_value=(active, excluded)), \
                     patch("cam_rag.method.pipeline.build_tree", return_value=tree), \
                     patch("cam_rag.method.pipeline.route", return_value=(routed, {"mode": "scripted"})):
                    result = CamPipeline(OfflineRetriever(docs), client, CamConfig(), 3, 20).run(self.example)
                self.assertEqual(result["cam_trace"]["status"], "complete")
                self.assertEqual(result["evidence_ids"], [docs[i]["id"] for i in expected])
                self.assertEqual(result["cam_trace"]["branches"][0]["evidence_ids"],
                                 [docs[i]["id"] for i in chosen_indices])

    def test_invalid_sentence_id_is_rejected_without_losing_valid_peer(self):
        extraction = self.extraction()
        extraction["F2"][0]["sentence_ids"] = ["P999-S1"]
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertIsNone(result["prediction"]["parse_error"])
        self.assertEqual([c["answer"] for c in trace["claims"]], ["three minutes"])
        self.assertEqual(len(trace["rejected_claims"]), 1)
        self.assertEqual(trace["rejected_claims"][0]["source_id"], "F2")
        self.assertIn("Every sentence ID", trace["rejected_claims"][0]["reason"])
        self.assertEqual(len(client.calls), 2)

    def test_sentence_lookup_preserves_source_whitespace(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        doc = {**self.doc, "text": self.doc["text"].replace(" ", "\t ")}
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
        result = CamPipeline(OfflineRetriever([doc]), client, CamConfig(), 1, 20).run(self.example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertEqual(result["cam_trace"]["rejected_claims"], [])
        self.assertEqual(result["cam_trace"]["claims"][0]["support_span"], QUOTE.replace(" ", "\t "))

    def test_http_retry_counts_are_not_reduced_to_stage_count(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), {"conditions": []}])
        generate = client.generate
        def generate_with_retry(prompt, max_tokens, json_schema=None):
            result = generate(prompt, max_tokens, json_schema)
            if len(client.calls) == 2:
                result["request_count"] = 2
                result["usage"] = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
                result["attempts"] = [{**result["attempts"][0], "finish_reason": "length"},
                                      {**result["attempts"][0], "frequency_penalty": .2}]
            return result
        client.generate = generate_with_retry
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        self.assertEqual(result["cam_trace"]["stage_requests"], 2)
        self.assertEqual(result["llm_calls"], 3)
        self.assertEqual(result["truncation_retries"], 1)
        self.assertEqual(result["usage"]["total_tokens"], 45)

    def test_abduction_format_retry_is_bounded_and_recorded(self):
        for repaired in (self.attribution(), "still not JSON"):
            with self.subTest(repair_succeeds=isinstance(repaired, dict)):
                client = ScriptedClient([extraction_output(self.extraction(), GAME_FRAME), "not an attribution object", repaired, {"conditions": []}])
                result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
                trace = result["cam_trace"]
                self.assertEqual(trace["status"], "complete")
                self.assertGreaterEqual(len(trace["rejected_attributions"]), 1)
                self.assertEqual(trace["abduction_format_retries"], 1)
                self.assertEqual([c["stage"] for c in trace["calls"]], [
                    "answer_extraction:0", "joint_abduction", "joint_abduction:format_retry", "tree_generation"])
                self.assertEqual(trace["llm_calls"], 4)
                self.assertEqual(trace["logical_stage_requests"], 4)
                self.assertEqual(trace["tree_leaf_count"], 2 if isinstance(repaired, dict) else 1)
                self.assertEqual(trace["calls"][-1]["stage"], "tree_generation")

    def test_invalid_claim_reference_rejects_relation_without_format_retry(self):
        invalid = self.attribution()
        invalid["clusters"][0]["claim_id"] = "C999"
        client = ScriptedClient([extraction_output(self.extraction(), GAME_FRAME), invalid, {"conditions": []}])
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["abduction_format_retries"], 0)
        self.assertEqual(trace["tree_leaf_count"], 1)
        self.assertTrue(any("representative" in v["reason"] for v in trace["rejected_attributions"]))

    def test_top_four_clusters_use_total_mass_in_one_joint_call(self):
        # Native passages with scripted numeric answers create five clusters;
        # the last two each have two members, so representative mass is misleading.
        docs = [{**d, "source_reliability": prior} for d, prior in zip(
            self.example["evidence"][:7], (.1, .2, 1., 1., 1., 1., 1.))]
        tables = index_sentences(docs)
        extraction = {d["id"]: [claim_output(answer, d["text"][:100], [next(iter(tables[d["id"]]))])]
                      for d, answer in zip(docs, ("1", "2", "3", "4", "4", "5", "5"))}
        selected = ("Y4", "Y5", "Y3", "Y2")
        representatives = dict(zip(selected, ("C4", "C6", "C3", "C2")))
        joint = {"clusters": [cluster_metadata(key, representatives[key], "", []) for key in selected],
                 "relations": [{"a": a, "b": b, "is_conflict": False, "relation": "Noise",
                                "reason_type": "compatible_answers",
                                "reason": "Scripted ordering check."} for a, b in combinations(selected, 2)]}
        client = ScriptedClient([extraction_output(extraction, GAME_FRAME), joint, {"conditions": []}])
        result = CamPipeline(OfflineRetriever(docs), client, CamConfig(claim_batch_size=7), 5, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["conflict_pairs_total"], 10)
        self.assertEqual(trace["abduction_cluster_ids"], list(selected))
        self.assertEqual([c["stage"] for c in trace["calls"]],
                         ["answer_extraction:0", "joint_abduction", "tree_generation"])
        self.assertEqual(len(trace["attributions"]), 6)
        self.assertEqual(len(trace["claims"]), 7)
        self.assertGreater(trace["answer_clusters"][3]["weight"], trace["answer_clusters"][2]["weight"])
        self.assertLess(trace["reliability"]["C4"], trace["reliability"]["C3"])


if __name__ == "__main__":
    unittest.main()
