"""Offline protocol tests: scripted stages over native text, no model/network calls.

These check orchestration, not embedding quality or LLM accuracy.
"""

import json
import unittest
from pathlib import Path

import numpy as np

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
        return {"text": json.dumps(next(self.outputs)), "finish_reason": "stop",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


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
        return {"is_conflict": True, "relation": relation,
                "condition_a": "in casual mode" if relation == "Conditional" else "",
                "condition_b": "in ranked mode" if relation == "Conditional" else "",
                "quote_a": QUOTE, "quote_b": QUOTE, "date_a": "", "date_b": "",
                "reason": "Offline protocol fixture, not a model prediction."}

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

    def test_empty_claims_with_real_scenario_restore_original_documents(self):
        with (ROOT / "data/normalized/conditionalqa/dev.jsonl").open(encoding="utf-8") as source:
            example = json.loads(next(source))
        self.assertTrue(example["query_context"]["scenario"])
        docs = example["evidence"][:2]
        client = ScriptedClient([{d["id"]: [] for d in docs}, {"conditions": []}])
        retriever = OfflineRetriever(docs)
        result = CamPipeline(retriever, client, CamConfig(), 2, 20).run(example)
        self.assertEqual(result["cam_trace"]["status"], "complete")
        self.assertTrue(result["cam_trace"]["strict_degeneration"])
        self.assertEqual(result["evidence_ids"], [d["id"] for d in docs])
        self.assertEqual(client.calls[-1]["prompt"], build_prompt(example, retriever.documents, "condition_first"))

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

    def test_bad_abduction_request_output_does_not_abort_generation(self):
        long_quote = {**self.attribution(), "quote_a": QUOTE * 5}
        for invalid in (long_quote, "not an attribution object"):
            with self.subTest(invalid_type=type(invalid).__name__):
                client = ScriptedClient([self.extraction(), invalid, {"conditions": []}])
                result = CamPipeline(OfflineRetriever([self.doc]), client, CamConfig(), 1, 20).run(self.example)
                trace = result["cam_trace"]
                self.assertEqual(trace["status"], "complete")
                self.assertEqual(len(trace["rejected_attributions"]), 1)
                self.assertIn("invalid structured output", trace["rejected_attributions"][0]["reason"])
                self.assertIsNone(trace["rejected_attributions"][0]["proposal"])
                self.assertEqual(trace["calls"][-1]["stage"], "tree_generation")

    def test_cluster_pairs_rank_total_mass_before_six_pair_cutoff(self):
        # Native passages with scripted numeric answers create five clusters;
        # the last two each have two members, so representative mass is misleading.
        docs = [{**d, "source_reliability": prior} for d, prior in zip(
            self.example["evidence"][:7], (.1, .2, 1., 1., 1., 1., 1.))]
        extraction = {d["id"]: [{"answer": answer, "statement": d["text"][:100],
                                 "quote": d["text"][:100]}]
                      for d, answer in zip(docs, ("1", "2", "3", "4", "4", "5", "5"))}
        rejected = {"is_conflict": False, "relation": "Noise", "condition_a": "", "condition_b": "",
                    "quote_a": "", "quote_b": "", "date_a": "", "date_b": "",
                    "reason": "Scripted ordering check only."}
        client = ScriptedClient([extraction, *[dict(rejected) for _ in range(6)], {"conditions": []}])
        result = CamPipeline(OfflineRetriever(docs), client, CamConfig(claim_batch_size=7), 5, 20).run(self.example)
        trace = result["cam_trace"]
        self.assertEqual(trace["status"], "complete")
        self.assertEqual(trace["conflict_pairs_total"], 10)
        self.assertEqual([c["stage"] for c in trace["calls"] if c["stage"].startswith("abduction:")],
                         ["abduction:" + pair for pair in
                          ("Y4,Y5", "Y3,Y4", "Y3,Y5", "Y2,Y4", "Y2,Y5", "Y1,Y4")])
        self.assertGreater(trace["answer_clusters"][3]["weight"], trace["answer_clusters"][2]["weight"])
        self.assertLess(trace["reliability"]["C4"], trace["reliability"]["C3"])


if __name__ == "__main__":
    unittest.main()
