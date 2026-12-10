"""Protocol invariants using frozen RAMDocs inputs and actual extracted Claims."""

import copy
import json
from pathlib import Path
import unittest

from cam_rag.method.claims import index_sentences
from cam_rag.method.config import StageOutputError
from cam_rag.method.joint_evidence import evidence_index, flat_prompt, materialize_joint

ROOT = Path(__file__).resolve().parents[1]


class JointEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "results/ramdocs_transfer_dev50_20261209/predictions_recovered_r2.jsonl"
        with path.open(encoding="utf-8") as source:
            cls.row = next(r for line in source if (r := json.loads(line))["method"] == "cam_rag"
                           and r["id"] == "ramdocs:test:110")
        with (ROOT / "data/normalized/ramdocs/test.jsonl").open(encoding="utf-8") as source:
            cls.example = next(r for line in source if (r := json.loads(line))["id"] == cls.row["id"])
        cls.trace = cls.row["cam_trace"]
        docs = {d["id"]: d for d in cls.example["evidence"]}
        cls.docs = [{**docs[i], "retrieval_score": 0.5} for i in cls.trace["candidate_ids"]]
        cls.claims = cls.trace["claims"]
        cls.tables = index_sentences(cls.docs)

    def joint(self):
        return {"question_constraints": "original question", "answer_type": "number",
                "checks": [{"claim_id": c["id"], "applicability": "applicable", "support": "supported",
                            "verdict": "active", "reason": "protocol fixture over actual extraction"}
                           for c in self.claims], "recovered": [], "relations": []}

    def test_flat_index_preserves_claim_local_exclusion_and_all_originals(self):
        excluded = {r["claim_id"] for r in self.trace["excluded"]}
        active = [i for i, c in enumerate(self.claims) if c["id"] not in excluded]
        index = evidence_index(self.trace, self.claims, active, "a0")
        self.assertEqual(excluded, {c["claim_id"] for c in index["claims"] if c["verdict"] == "excluded"})
        prompt = flat_prompt(self.example, self.docs, index)
        for doc in self.docs:
            self.assertIn(doc["text"], prompt)
        self.assertNotIn('"gold_answers"', prompt)

    def test_missing_check_and_cross_source_recovery_rejected(self):
        data = self.joint()
        data["checks"].pop()
        with self.assertRaises(StageOutputError):
            materialize_joint(data, self.claims, self.docs, self.tables)
        data = self.joint()
        a, b = self.docs[:2]
        data["recovered"] = [{"answer": "protocol check", "statement": "protocol check", "condition": "",
                              "source_id": a["id"], "sentence_ids": list(self.tables[b["id"]])[:1]}]
        with self.assertRaises(StageOutputError):
            materialize_joint(data, self.claims, self.docs, self.tables)

    def test_unresolved_contradiction_retains_both_claims_as_uncertain(self):
        data = self.joint()
        ids = [c["id"] for c in self.claims[:2]]
        data["checks"][0]["verdict"] = "excluded"
        data["relations"] = [{"claim_ids": ids, "relation": "contradiction", "resolution": "unresolved",
                              "evidence_ids": [self.docs[0]["id"]], "reason": "no reliable resolution"}]
        materialize_joint(data, self.claims, self.docs, self.tables)
        self.assertEqual([c["verdict"] for c in data["checks"][:2]], ["uncertain", "uncertain"])
        trace = {"joint_evidence": copy.deepcopy(data)}
        index = evidence_index(trace, self.claims, [], "a1")
        self.assertTrue(index["unresolved"])


if __name__ == "__main__":
    unittest.main()
