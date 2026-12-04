"""Offline protocol tests: scripted stages over native text, no model/network calls.

These check orchestration, not embedding quality or LLM accuracy.
"""

import json
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cam_rag.baselines.prompts import answer_contract
from cam_rag.evaluate import score
from cam_rag.method.config import CamConfig
from cam_rag.method.pipeline import CamPipeline
from cam_rag.prompts import build_prompt

ROOT = Path(__file__).resolve().parents[1]
QUOTE = "Matches last only four minutes for a casual and three minutes for a ranked."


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

    def extraction(self):
        return {"F2": [{"answer": answer, "statement": statement, "quote": QUOTE} for answer, statement in (
            ("four minutes", "A casual match lasts four minutes."),
            ("three minutes", "A ranked match lasts three minutes."))]}

    def attribution(self, relation="Conditional"):
        return {"clusters": [
                    {"cluster_id": "Y1", "condition": "in casual mode" if relation == "Conditional" else "",
                     "quote": QUOTE, "date": ""},
                    {"cluster_id": "Y2", "condition": "in ranked mode" if relation == "Conditional" else "",
                     "quote": QUOTE, "date": ""}],
                "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True, "relation": relation,
                               "reason": "Offline fixture."}]}

    def test_one_cluster_pair_two_shared_passage_leaves_one_final_call(self):
        retriever = OfflineRetriever([self.doc])
        client = ScriptedClient([self.extraction(), self.attribution(), {"conditions": []}])
        pipeline = CamPipeline(retriever, client, CamConfig(), 1, 20)
        result = pipeline.run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["conflict_pairs_total"], 1)
        self.assertEqual(trace["tree_leaf_count"], 2)
        self.assertEqual(len(client.calls), 3)
        self.assertIsNotNone(client.calls[0]["schema"])
        self.assertIsNone(client.calls[1]["schema"])
        self.assertIsNone(client.calls[2]["schema"])
        self.assertIsNotNone(trace["calls"][1]["validation_schema"])
        self.assertEqual(result["evidence_ids"], ["F2"])
        self.assertTrue(all(n["evidence_ids"] == ["F2"] for n in trace["tree"]["children"]))
        self.assertIn('"support_spans"', client.calls[-1]["prompt"])
        self.assertFalse(trace["strict_degeneration"])
        self.assertEqual(sum(c["stage"] == "tree_generation" for c in trace["calls"]), 1)
        replayed = pipeline.run(self.example, trace)
        self.assertEqual(replayed["cam_trace"]["llm_calls"], 0)
        self.assertEqual(replayed["cam_trace"]["logical_llm_calls"], 3)
        self.assertEqual(replayed["usage"]["total_tokens"], 0)

    def test_consensus_skips_abduction_and_restores_exact_cf_protocol(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        client = ScriptedClient([extraction, {"conditions": []}])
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
        client = ScriptedClient([self.extraction(), self.attribution("Noise"), {"conditions": []}])
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["tree_leaf_count"], 1)
        self.assertEqual(trace["tree"]["candidate_splits"], [])
        self.assertEqual(trace["unresolved_noise"], [["Y1", "Y2"]])
        self.assertTrue(trace["strict_degeneration"])
        self.assertTrue(trace["unresolved_noise_forwarded"])
        self.assertIn("Unresolved evidence conflicts", client.calls[-1]["prompt"])

    def test_unsplit_faitheval_noise_reaches_native_final_generation(self):
        with (ROOT / "data/normalized/faitheval/inconsistent/test.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(source))
        docs = example["evidence"]
        quotes = [f"{name} picked up the remaining four for £1.3bn." for name in ("Sky", "Hulu")]
        for doc, quote in zip(docs, quotes):
            self.assertIn(quote, doc["text"])
        extraction = {doc["id"]: [{"answer": name, "statement": quote, "quote": quote}]
                      for doc, name, quote in zip(docs, ("Sky", "Hulu"), quotes)}
        joint = {"clusters": [{"cluster_id": key, "condition": "", "quote": quote, "date": ""}
                              for key, quote in zip(("Y1", "Y2"), quotes)],
                 "relations": [{"a": "Y1", "b": "Y2", "is_conflict": True, "relation": "Noise",
                                "reason": "Different purchasers in the same context."}]}
        retriever = OfflineRetriever(docs)
        # Orthogonal answers isolate forwarding from embedding quality in this protocol regression.
        retriever.encode_texts = lambda texts: np.eye(len(texts))
        client = ScriptedClient([extraction, joint, {"answer": "conflict"}])
        result = CamPipeline(retriever, client, CamConfig(), 2, 20).run(example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertTrue(trace["strict_degeneration"])
        self.assertEqual(trace["unresolved_noise"], [["Y1", "Y2"]])
        self.assertTrue(trace["unresolved_noise_forwarded"])
        self.assertEqual(trace["generation_contract"], "task_native")
        prompt = client.calls[-1]["prompt"]
        self.assertIn(answer_contract(example), prompt)
        self.assertIn('"Sky"', prompt)
        self.assertIn('"Hulu"', prompt)
        self.assertIn("Unresolved evidence conflicts", prompt)
        self.assertNotIn('"conditions":', prompt)
        self.assertEqual(result["prediction"]["final_answer"], "conflict")

    def test_empty_claims_with_real_scenario_restore_original_documents(self):
        with (ROOT / "data/normalized/conditionalqa/dev.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(source))
        self.assertTrue(example["query_context"]["scenario"])
        docs = example["evidence"][:2]
        client = ScriptedClient([{d["id"]: [] for d in docs}, {"answers": []}])
        retriever = OfflineRetriever(docs)
        result = CamPipeline(retriever, client, CamConfig(), 2, 20).run(example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertTrue(result["cam_trace"]["strict_degeneration"])
        self.assertEqual(result["evidence_ids"], [d["id"] for d in docs])
        self.assertIn(answer_contract(example), client.calls[-1]["prompt"])
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(example, retriever.documents, "flat"))
        self.assertEqual(result["cam_trace"]["generation_contract"], "flat")
        self.assertFalse(result["cam_trace"]["unresolved_noise_forwarded"])
        self.assertEqual(result["prediction"]["answers"], [])

    def test_conditional_flat_degeneration_preserves_native_scoring(self):
        with (ROOT / "data/normalized/conditionalqa/train.jsonl").open(encoding="utf-8") as source:
            example = next(r for r in map(json.loads, source) if r["id"] == "conditionalqa:v1_0:train:356")
        doc = next(d for d in example["evidence"] if d["id"] == "P10")
        response = {"answers": [{"answer": "no", "citations": ["Fragment 1"], "condition_citations": []}]}
        client = ScriptedClient([{doc["id"]: []}, response])
        result = CamPipeline(OfflineRetriever([doc]), client, CamConfig(), 1, 20).run(example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        final = result["cam_trace"]["calls"][-1]
        saved = json.loads(final["response"]["text"])
        self.assertEqual(list(saved), ["answers"])
        self.assertEqual(final["prompt"], build_prompt(example, [doc], "flat"))
        self.assertNotIn('First field: "reasoning"', final["prompt"])
        self.assertEqual(result["prediction"]["answers"][0]["condition_evidence_ids"], [])
        self.assertEqual(score(example, result["prediction"])["F1_with_conditions"], 1.0)

    def test_split_evidence_contains_only_routed_leaf_topk(self):
        # Native passages isolate pooling from the separately tested arbitration/routing logic.
        docs = self.example["evidence"][:7]
        extraction = {d["id"]: [{"answer": "same", "statement": d["text"][:80], "quote": d["text"][:80]}]
                      for d in docs if d != docs[2]}
        extraction[docs[0]["id"]].append({"answer": "same", "statement": docs[0]["text"][:60],
                                          "quote": docs[0]["text"][:60]})
        extraction[docs[2]["id"]] = []
        # Claims: document 0 has indices 0/1, document 1 has 2, documents 3..6 have 3..6.
        active = [0, 3, 4, 5, 6]
        excluded = [{"index": 1, "by": 0, "reason": "scripted"},
                    {"index": 2, "by": 3, "reason": "scripted"}]
        chosen = {"id": "chosen", "conditions": ["applicable scope"], "indices": [3, 4, 5, 6],
                  "evidence_ids": [d["id"] for d in docs[3:]], "children": []}
        other = {"id": "other", "conditions": ["other scope"], "indices": [0],
                 "evidence_ids": [docs[0]["id"]], "children": []}
        tree = {"id": "root", "children": [chosen, other]}
        for routed, expected in (([chosen], (3, 4, 5)), ([chosen, other], (0, 3, 4, 5))):
            with self.subTest(routed=[node["id"] for node in routed]):
                client = ScriptedClient([extraction, {"conditions": []}])
                with patch("cam_rag.method.pipeline.arbitrate", return_value=(active, excluded)), \
                     patch("cam_rag.method.pipeline.build_tree", return_value=tree), \
                     patch("cam_rag.method.pipeline.route", return_value=(routed, {"mode": "scripted"})):
                    result = CamPipeline(OfflineRetriever(docs), client, CamConfig(), 3, 20).run(self.example)
                self.assertEqual(result["cam_trace"]["status"], "complete")
                self.assertEqual(result["evidence_ids"], [docs[i]["id"] for i in expected])
                self.assertEqual(result["cam_trace"]["branches"][0]["evidence_ids"],
                                 [d["id"] for d in docs[3:6]])

    def test_unquoted_claim_is_rejected_without_losing_valid_peer(self):
        extraction = self.extraction()
        extraction["F2"][0]["quote"] = "THIS SENTENCE IS ABSENT FROM THE SOURCE"
        client = ScriptedClient([extraction, {"conditions": []}])
        result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertIsNone(result["prediction"]["parse_error"])
        self.assertEqual([c["answer"] for c in trace["claims"]], ["three minutes"])
        self.assertEqual(len(trace["rejected_claims"]), 1)
        self.assertEqual(trace["rejected_claims"][0]["source_id"], "F2")
        self.assertIn("verbatim", trace["rejected_claims"][0]["reason"])
        self.assertEqual(len(client.calls), 2)

    def test_claim_whitespace_is_normalized_before_grounding(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        extraction["F2"][0]["quote"] = QUOTE.replace(" ", " \n\t ")
        doc = {**self.doc, "text": self.doc["text"].replace(" ", "\t ")}
        client = ScriptedClient([extraction, {"conditions": []}])
        result = CamPipeline(OfflineRetriever([doc]), client, CamConfig(), 1, 20).run(self.example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertEqual(result["cam_trace"]["rejected_claims"], [])
        self.assertEqual(result["cam_trace"]["claims"][0]["quote"], QUOTE)

    def test_http_retry_counts_are_not_reduced_to_stage_count(self):
        extraction = self.extraction()
        extraction["F2"] = extraction["F2"][:1]
        client = ScriptedClient([extraction, {"conditions": []}])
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

    def test_bad_abduction_request_output_does_not_abort_generation(self):
        long_quote = self.attribution()
        long_quote["clusters"][0]["quote"] = QUOTE * 5
        for invalid in (long_quote, "not an attribution object"):
            with self.subTest(invalid_type=type(invalid).__name__):
                client = ScriptedClient([self.extraction(), invalid, {"conditions": []}])
                result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
                trace = result["cam_trace"]
                self.assertEqual(trace["status"], "complete")
                self.assertGreaterEqual(len(trace["rejected_attributions"]), 1)
                reasons = [v["reason"] for v in trace["rejected_attributions"]]
                self.assertTrue(any("too long" in v or "invalid structured output" in v for v in reasons))
                self.assertEqual(trace["calls"][-1]["stage"], "tree_generation")

    def test_top_four_clusters_use_total_mass_in_one_joint_call(self):
        # Native passages with scripted numeric answers create five clusters;
        # the last two each have two members, so representative mass is misleading.
        docs = [{**d, "source_reliability": prior} for d, prior in zip(
            self.example["evidence"][:7], (.1, .2, 1., 1., 1., 1., 1.))]
        extraction = {d["id"]: [{"answer": answer, "statement": d["text"][:100],
                                 "quote": d["text"][:100]}]
                      for d, answer in zip(docs, ("1", "2", "3", "4", "4", "5", "5"))}
        selected = ("Y4", "Y5", "Y3", "Y2")
        joint = {"clusters": [{"cluster_id": key, "condition": "", "quote": "", "date": ""}
                               for key in selected],
                 "relations": [{"a": a, "b": b, "is_conflict": False, "relation": "Noise",
                                "reason": "Scripted ordering check."} for a, b in combinations(selected, 2)]}
        client = ScriptedClient([extraction, joint, {"conditions": []}])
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
