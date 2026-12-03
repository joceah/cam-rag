"""Method invariants on real benchmark inputs; scripted calls do not test LLM quality."""

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from cam_rag.baselines import PAPER_BASELINES
from cam_rag.baselines.config import BaselineConfig
from cam_rag.baselines.faithful import select_aligned, sentence_chunks
from cam_rag.baselines.pipeline import PaperBaselinePipeline, output_object
from cam_rag.baselines.prompts import (CONDITIONAL_CITATION_RULES, astute_answer_prompt, chain_of_note_prompt,
                                       faithful_answer_prompt)
from cam_rag.method.generation import tree_prompt
from cam_rag.prompts import build_prompt
from cam_rag.run import read_examples

ROOT = Path(__file__).resolve().parents[1]


class ScriptedClient:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, prompt, max_tokens):
        self.calls.append((prompt, max_tokens))
        value = next(self.outputs)
        if isinstance(value, dict) and "finish_reason" in value:
            return value
        text = value if isinstance(value, str) else json.dumps(value)
        return {"text": text, "finish_reason": "stop", "request_count": 1,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "attempts": [{"text": text, "finish_reason": "stop"}]}


class PaperBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = next(read_examples([ROOT / "data/normalized/condambigqa/train.jsonl"], 1, {}))
        cls.documents = cls.example["evidence"][:3]
        cls.config = BaselineConfig.load(ROOT / "configs/baselines.json")

    def test_no_gold_fields_in_initial_or_final_prompts(self):
        for relative in ("condambigqa/train.jsonl", "conditionalqa/dev.jsonl", "faitheval/inconsistent/test.jsonl"):
            example = next(read_examples([ROOT / "data/normalized" / relative], 1, {}))
            changed = copy.deepcopy(example)
            changed["references"] = [{"answer": "GOLD_MUST_NOT_LEAK"}]
            changed["metadata"] = {"source_answers": "GOLD_MUST_NOT_LEAK"}
            docs = example["evidence"][:3]
            pipeline = PaperBaselinePipeline(None, self.config)
            for method in PAPER_BASELINES:
                self.assertEqual(pipeline.prepare(example, method, docs, 2048),
                                 pipeline.prepare(changed, method, docs, 2048))
            for build in (lambda e: chain_of_note_prompt(e, docs),
                          lambda e: astute_answer_prompt(e, "INITIAL", "PREVIOUS"),
                          lambda e: faithful_answer_prompt(e, docs, [])):
                self.assertEqual(build(example), build(changed))

    def test_stage_json_uses_first_complete_object_with_extra_data(self):
        facts = {"facts": [self.documents[0]["text"][:80]]}
        self.assertEqual(output_object(json.dumps(facts) + '}\n{"facts":[]}'), facts)

    def test_con_notes_are_required_in_original_order_and_citations_map_back(self):
        docs = list(reversed(self.documents))
        notes = [{"fragment": f"Fragment {i+1}", "note": d["text"][:100]} for i, d in enumerate(docs)]
        answer = {"notes": notes, "answers": [{"answer": "example", "citations": ["Fragment 1"]}]}
        client = ScriptedClient([answer])
        row = PaperBaselinePipeline(client, self.config).run(self.example, "chain_of_note", docs, 2048)
        self.assertIsNone(row["prediction"]["parse_error"])
        self.assertEqual(row["prediction"]["answers"][0]["evidence_ids"], [docs[0]["id"]])
        self.assertEqual(row["stage_requests"], 1)
        answer["notes"] = list(reversed(notes))
        bad = PaperBaselinePipeline(ScriptedClient([answer]), self.config).run(self.example, "chain_of_note", docs, 2048)
        self.assertIn("one reading note", bad["prediction"]["parse_error"])

    def test_conditional_citation_premise_rule_reaches_all_seven_methods(self):
        ids = {"conditionalqa:v1_0:train:356", "conditionalqa:v1_0:train:383"}
        examples = list(read_examples([ROOT / "data/normalized/conditionalqa/train.jsonl"], None, {}, ids))
        self.assertEqual(len(examples), 2)
        self.assertFalse(examples[0]["references"][0]["native_conditions"])
        self.assertTrue(examples[1]["references"][0]["native_conditions"])
        for example in examples:
            docs = example["evidence"][:5]
            branches = [{"node_id": "root", "conditions": [], "evidence_ids": [d["id"] for d in docs]}]
            prompts = {method: build_prompt(example, docs, method) for method in ("flat", "mmr", "condition_first")}
            prompts.update(chain_of_note=chain_of_note_prompt(example, docs),
                           astute_rag=astute_answer_prompt(example, "INITIAL"),
                           faithful_rag=faithful_answer_prompt(example, docs, []),
                           cam_rag=tree_prompt(example, docs, branches))
            for method, prompt in prompts.items():
                with self.subTest(id=example["id"], method=method):
                    self.assertIn(CONDITIONAL_CITATION_RULES, prompt)
                    self.assertIn('"condition_citations": []', prompt)
                    self.assertIn('only original "Fragment X" labels', prompt)
                    self.assertIn('NEVER put condition text', prompt)

    def test_astute_iterations_keep_initial_and_previous_context(self):
        group = {"summary": self.documents[0]["text"][:80], "sources": ["Fragment 1", "Internal 1"]}
        final = {"groups": [{**group, "answer": "example", "confidence": 0.8}], "answers": []}
        client = ScriptedClient(["MEMORY_ONLY", {"groups": [group]}, {"groups": [group]}, final])
        row = PaperBaselinePipeline(client, replace(self.config, astute_iterations=3)).run(
            self.example, "astute_rag", self.documents, 2048)
        self.assertIsNone(row["prediction"]["parse_error"])
        self.assertEqual(row["stage_requests"], 4)
        self.assertNotIn(self.documents[0]["text"], client.calls[0][0])
        for prompt, _ in client.calls[1:]:
            self.assertIn(self.documents[0]["text"], prompt)
            self.assertIn("MEMORY_ONLY", prompt)
        self.assertIn("Previous consolidation:", client.calls[2][0])
        self.assertIn(json.dumps({"groups": [group]}), client.calls[3][0])
        self.assertEqual(row["usage"]["total_tokens"], 60)

    def test_astute_rejects_invented_source_without_flat_fallback(self):
        final = {"groups": [{"summary": "claim", "sources": ["Fragment 99"],
                             "answer": "guess", "confidence": 0.5}], "answers": []}
        client = ScriptedClient(["I don't know", final])
        row = PaperBaselinePipeline(client, self.config).run(self.example, "astute_rag", self.documents, 2048)
        self.assertIn("valid original source", row["prediction"]["parse_error"])
        self.assertEqual(len(client.calls), 2)

    def test_faithful_mining_precedes_external_alignment_and_self_think(self):
        docs = self.documents
        class Alignment:
            def align(inner, facts, documents):
                self.assertEqual(facts, ["A fact with 1996 and 3.5 preserved."])
                self.assertEqual(documents, docs)
                chunk = {"source_id": docs[0]["id"], "fragment": 1, "text": docs[0]["text"], "score": 0.9}
                return [chunk], [chunk]
        client = ScriptedClient(["REQUIRED_KNOWLEDGE", "SELF_BACKGROUND",
                                 {"facts": ["A fact with 1996 and 3.5 preserved."]},
                                 {"reason": "evidence comparison", "answers": []}])
        row = PaperBaselinePipeline(client, self.config, Alignment()).run(self.example, "faithful_rag", docs, 2048)
        self.assertIsNone(row["prediction"]["parse_error"])
        self.assertEqual([c["stage"] for c in row["baseline_trace"]["calls"]],
                         ["self_knowledge", "self_context", "self_facts", "self_think"])
        self.assertIn("REQUIRED_KNOWLEDGE", client.calls[1][0])
        self.assertIn("SELF_BACKGROUND", client.calls[2][0])
        for prompt, _ in client.calls[:3]:
            self.assertNotIn(docs[0]["text"], prompt)
        for doc in docs:
            self.assertIn(doc["text"], client.calls[-1][0])
        self.assertEqual(row["llm_calls"], 4)
        self.assertEqual(row["usage"]["total_tokens"], 60)

    def test_alignment_uses_each_fact_then_global_max_and_deduplicates_text(self):
        chunks = [{"source_id": d["id"], "fragment": i+1, "text": d["text"]} for i, d in enumerate(self.documents)]
        chunks.append({**chunks[0], "fragment": 4})
        # Fact 0 prefers chunk 0; fact 1 prefers chunk 1. A mean over facts would
        # incorrectly prefer chunk 2. A query-to-context ranking is not involved.
        facts = np.eye(2)
        vectors = np.array([[1, 0], [0, 1], [0.707, 0.707], [1, 0]])
        selected = select_aligned(["fact 0", "fact 1"], chunks, facts, vectors, 2, 2)
        self.assertEqual([c["text"] for c in selected], [chunks[0]["text"], chunks[1]["text"]])
        self.assertEqual([c["fact_index"] for c in selected], [0, 1])

    def test_chunking_never_adds_empty_or_cross_document_chunks(self):
        chunks = sentence_chunks(self.documents, 1, lambda text: [text])
        self.assertEqual(len(chunks), len(self.documents))
        for chunk, document in zip(chunks, self.documents):
            self.assertEqual(chunk["text"], document["text"])
            self.assertEqual(chunk["source_id"], document["id"])

    def test_truncated_stage_stops_and_keeps_both_attempts_cost(self):
        response = {"text": "incomplete", "finish_reason": "length", "request_count": 2,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                    "attempts": [{"finish_reason": "length"}, {"finish_reason": "length"}]}
        client = ScriptedClient([response])
        row = PaperBaselinePipeline(client, self.config).run(self.example, "faithful_rag", self.documents, 2048)
        self.assertIn("truncated", row["prediction"]["parse_error"])
        self.assertEqual(row["stage_requests"], 1)
        self.assertEqual(row["llm_calls"], 2)
        self.assertEqual(row["truncation_retries"], 1)
        self.assertEqual(row["usage"]["total_tokens"], 30)

    def test_empty_real_faitheval_context_has_no_fabricated_evidence(self):
        example = next(e for e in read_examples([ROOT / "data/normalized/faitheval/unanswerable/test.jsonl"], None, {})
                       if not e["evidence"])
        client = ScriptedClient([{"notes": [], "answer": "unknown"}])
        row = PaperBaselinePipeline(client, self.config).run(example, "chain_of_note", [], 2048)
        self.assertIsNone(row["prediction"]["parse_error"])
        self.assertEqual(row["prediction"]["final_answer"], "unknown")
        self.assertEqual(row["baseline_trace"]["notes"], [])


if __name__ == "__main__":
    unittest.main()
