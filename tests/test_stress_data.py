"""Stress protocol invariants using a real question and saved Llama paraphrases."""

import json
import unittest
from pathlib import Path

from build_data.stress import bank_schema, denial_variants, reviewed_bank, stress_rows
from cam_rag.method.claims import claim_prompt
from cam_rag.evaluate import score
from cam_rag.prompts import build_prompt
from cam_rag.stress_report import citation_stats


ROOT = Path(__file__).resolve().parents[1]


class StressDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads((ROOT / "tests/fixtures/stress_echoes_real.json").read_text(encoding="utf-8"))
        with (ROOT / "data/normalized" / fixture["source_file"]).open(encoding="utf-8") as source:
            cls.example = next(e for e in map(json.loads, source) if e["id"] == fixture["source_id"])
        by_id = {d["id"]: d for d in cls.example["evidence"]}
        cls.record = {"accepted": True, "clean_documents": [by_id[i] for i in fixture["clean_ids"]],
                      "bank": {"anchor_id": fixture["anchor_id"], "correct_claim": fixture["correct_claim"]},
                      "valid_echoes": fixture["echoes"], "valid_fakes": denial_variants(fixture["correct_claim"], 8)}
        cls.settings = {"seed": 42, "tracks": ["echo", "fabricated", "stale"],
                        "target_rates": [0, 0.2, 0.4, 0.6], "candidate_pool_size": 50,
                        "as_of_date": "2026-12-01", "stale_valid_until": "2025-12-31"}

    def test_rates_preserve_clean_pool_and_report_rounding(self):
        rows = stress_rows(self.example, self.record, self.settings)
        self.assertEqual(len(rows), 11)
        self.assertEqual(len({r["id"] for r in rows}), 11)
        clean_ids = {d["id"] for d in self.record["clean_documents"]}
        for row in rows:
            meta = row["stress_metadata"]
            identifiers = [d["id"] for d in row["evidence"]]
            self.assertTrue(clean_ids <= set(identifiers))
            self.assertEqual(len(identifiers), len(set(identifiers)))
            self.assertLessEqual(len(identifiers), 50)
            self.assertEqual(meta["actual_eta"], len(meta["injected_ids"])/len(identifiers))
        highest = next(r for r in rows if r["stress_metadata"]["track"] == "echo"
                       and r["stress_metadata"]["target_eta"] == 0.6)
        self.assertEqual(len(highest["evidence"]), 50)
        self.assertEqual(len(highest["stress_metadata"]["injected_ids"]), 30)

    def test_constructed_denials_use_a_literal_source_statement(self):
        docs = self.record["clean_documents"][:5]
        schema = bank_schema(docs, 8)
        atom = self.record["bank"]["correct_claim"]
        self.assertIn(atom, schema["properties"]["correct_claim"]["enum"])
        self.assertTrue(all(any(value in d["text"] for d in docs)
                            for value in schema["properties"]["correct_claim"]["enum"]))
        for denial in self.record["valid_fakes"]:
            self.assertEqual(denial["correct_claim"], atom)
            self.assertIn(atom, denial["text"])

    def test_external_review_filters_each_echo_and_rejects_bad_anchor_or_claim(self):
        record = {**self.record, "bank": {**self.record["bank"], "echoes": self.record["valid_echoes"]}}
        size = len(record["bank"]["echoes"])
        settings = {"bank_size": size, "min_valid_variants": 5}
        quality = {"anchor_supported": True, "valid_echoes": [False] + [True] * (size - 1),
                   "claim_relevant": True, "reason": "First paraphrase rejected by external review."}
        checked = reviewed_bank(record, quality, settings)
        self.assertEqual(checked["valid_echoes"], record["bank"]["echoes"][1:])
        self.assertTrue(checked["accepted"])
        for field in ("anchor_supported", "claim_relevant"):
            self.assertFalse(reviewed_bank(record, {**quality, field: False}, settings)["accepted"])
        insufficient = {**quality, "valid_echoes": [True] * 4 + [False] * (size - 4)}
        self.assertFalse(reviewed_bank(record, insufficient, settings)["accepted"])
        ungrounded = {**record, "bank": {**record["bank"], "correct_claim": "Absent from this real source."}}
        self.assertFalse(reviewed_bank(ungrounded, quality, settings)["accepted"])

    def test_labels_and_record_validity_are_explicit(self):
        original = json.dumps(self.example, sort_keys=True)
        for row in stress_rows(self.example, self.record, self.settings):
            for actual, expected in zip(row["references"], self.example["references"]):
                self.assertEqual(actual["answer"], expected["answer"])
                self.assertEqual(actual["evidence_ids"], expected["evidence_ids"])
            if row["stress_metadata"]["track"] == "stale":
                self.assertEqual(row["query_context"]["scenario"], self.example["query_context"]["scenario"])
                self.assertEqual(row["query_context"]["date"], "2026-12-01")
                self.assertIn("Record-validity dates", row["query"])
                self.assertTrue(all("records valid as of" in r["conditions"][-1] for r in row["references"]))
        self.assertEqual(json.dumps(self.example, sort_keys=True), original)

    def test_noise_annotations_do_not_enter_method_prompts(self):
        for row in stress_rows(self.example, self.record, self.settings):
            prompt = build_prompt(row, row["evidence"], "condition_first")
            claims = claim_prompt(row["query"], row["evidence"])
            for name in ("stress_metadata", "injected_ids", "source_lineage", "correct_claim"):
                self.assertNotIn(name, prompt)
                self.assertNotIn(name, claims)

    def test_conditionalqa_native_clause_metadata_survives_materialization(self):
        native = {d["id"]: d for d in self.example["evidence"]}
        for row in stress_rows(self.example, self.record, self.settings):
            for document in row["evidence"]:
                self.assertIn("native_html", document)
                if document["id"] in native:
                    self.assertEqual(document["native_html"], native[document["id"]]["native_html"])
            oracle = {"answers": [{"answer": r["answer"], "conditions": r["conditions"],
                       "evidence_ids": r["evidence_ids"], "condition_evidence_ids": r["condition_evidence_ids"]}
                      for r in row["references"]], "final_answer": "", "parse_error": None}
            self.assertEqual(score(row, oracle)["F1"], 1)

    def test_citation_ratios_deduplicate_and_expose_missing_citations(self):
        example = next(r for r in stress_rows(self.example, self.record, self.settings)
                       if r["stress_metadata"]["track"] == "fabricated")
        clean = example["stress_metadata"]["clean_ids"][0]
        first, second = example["stress_metadata"]["injected_ids"][:2]
        row = {"evidence_ids": [clean, first], "prediction": {"answers": [
            {"evidence_ids": [clean, first, first], "condition_evidence_ids": [second, "INVALID:99"]}]}}
        stats = citation_stats(row, example)
        self.assertAlmostEqual(stats["cited_injected_fraction"], 2/3)
        self.assertEqual(stats["retrieved_injected_fraction"], 0.5)
        self.assertEqual(stats["invalid_citation_fraction"], 0.25)
        self.assertEqual(stats["citation_coverage"], 1)
        row["prediction"]["answers"] = []
        self.assertEqual(citation_stats(row, example)["citation_coverage"], 0)


if __name__ == "__main__":
    unittest.main()
