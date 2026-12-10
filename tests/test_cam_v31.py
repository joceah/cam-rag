"""Protocol invariants using frozen RAMDocs inputs and actual extracted Claims."""

import copy
import json
from pathlib import Path
import unittest

from cam_rag.method.claims import index_sentences
from cam_rag.method.config import StageOutputError
from cam_rag.method.joint_evidence import evidence_index, flat_prompt, materialize_joint, joint_schema
from cam_rag.method.output_protocol import decode_object, decode_final, final_schema
from jsonschema import validate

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
                "checks": {c["id"]: {"applicability": "applicable", "support": "supported",
                            "verdict": "active", "reason": "protocol fixture over actual extraction"}
                           for c in self.claims}, "recovered": [], "relations": []}

    def test_flat_index_preserves_claim_local_exclusion_and_all_originals(self):
        excluded = {r["claim_id"] for r in self.trace["excluded"]}
        active = [i for i, c in enumerate(self.claims) if c["id"] not in excluded]
        index = evidence_index(self.trace, self.claims, active, "a0")
        self.assertEqual(excluded, {c["claim_id"] for c in index["claims"] if c["verdict"] == "excluded"})
        prompt = flat_prompt(self.example, self.docs, index)
        for doc in self.docs:
            self.assertIn(doc["text"], prompt)
        self.assertNotIn('"gold_answers"', prompt)

    def test_missing_check_and_cross_source_recovery_are_local(self):
        data = self.joint()
        cid = self.claims[-1]['id']
        data["checks"].pop(cid)
        materialize_joint(data, self.claims, self.docs, self.tables)
        self.assertEqual(data['checks'][-1]['verdict'], 'uncertain')
        self.assertEqual(data['component_audit']['missing_checks'], [cid])
        self.assertEqual(data['component_audit']['accepted_checks'], len(self.claims)-1)
        data = self.joint()
        a, b = self.docs[:2]
        data["recovered"] = [{"answer": "protocol check", "statement": "protocol check", "condition": "",
                              "sentence_ids": [next(iter(self.tables[a['id']])), next(iter(self.tables[b['id']]))],
                              "applicability": "applicable", "support": "supported", "verdict": "active", "reason": "check"}]
        self.assertEqual(materialize_joint(data, self.claims, self.docs, self.tables, recover=True), [])
        self.assertEqual(len(data['component_audit']['rejected']), 1)
        self.assertEqual(data['component_audit']['accepted_checks'], len(self.claims))

    def test_unresolved_contradiction_retains_both_claims_as_uncertain(self):
        data = self.joint()
        ids = [c["id"] for c in self.claims[:2]]
        data["checks"][ids[0]]["verdict"] = "excluded"
        data["relations"] = [{"claim_ids": ids, "relation": "contradiction", "resolution": "unresolved",
                              "evidence_ids": [next(iter(self.tables[self.docs[0]["id"]]))], "reason": "no reliable resolution"}]
        materialize_joint(data, self.claims, self.docs, self.tables)
        self.assertEqual([c["verdict"] for c in data["checks"][:2]], ["uncertain", "uncertain"])
        trace = {"joint_evidence": copy.deepcopy(data)}
        index = evidence_index(trace, self.claims, [], "a1")
        self.assertTrue(index["unresolved"])

    def test_schema_and_no_invented_references(self):
        data = self.joint()
        validate(data, joint_schema(self.claims, self.docs, self.tables))
        data['relations'] = [{"claim_ids": [c['id'] for c in self.claims[:2]],
                              "relation": "contradiction", "resolution": "unresolved",
                              "evidence_ids": ['missing'], "reason": 'invalid citation'}]
        materialize_joint(data, self.claims, self.docs, self.tables)
        self.assertEqual(data['relations'], [])
        self.assertEqual(data['component_audit']['accepted_checks'], len(self.claims))

    def test_recovery_duplicate_cannot_bypass_uncertainty(self):
        data = self.joint()
        c = self.claims[0]
        data['checks'][c['id']]['verdict'] = 'uncertain'
        data['recovered'] = [{k: c[k] for k in ('answer', 'statement', 'condition', 'sentence_ids')} |
                             dict(applicability='applicable', support='supported', verdict='active', reason='duplicate')]
        self.assertEqual(materialize_joint(data, self.claims, self.docs, self.tables, recover=True), [])
        self.assertEqual(data['checks'][0]['verdict'], 'uncertain')

    def test_format_does_not_select_first_or_nested_answer(self):
        for text in ('{"answers": []} {"answers": []}', '{"answers": [], "answers": []}',
                     '{"answers": [{"answer":"x"}]'):
            with self.assertRaises(StageOutputError):
                decode_object(text)
        self.assertEqual(decode_object('```json\n{"answers": []}\n```'), {'answers': []})
        self.assertNotIn('maxItems', final_schema(self.example, self.docs)['properties']['answers'])

    def test_complete_labelled_array_normalization_preserves_content(self):
        # Historical #111 emitted labelled fields; #57 omitted only the outer }.
        answer = {'answer': self.claims[0]['answer'], 'citations': ['Fragment 1']}
        array = json.dumps([answer])
        for text in ('reasoning: supplied evidence\n\nanswers: ' + array,
                     'reasoning: supplied evidence\n\n{"answers": ' + array):
            self.assertEqual(decode_final(text), {'answers': [answer]})
        for text in ('answers: ' + array[:-1], 'answers: ' + array + '\nanswers: []',
                     'answers: ' + array + '\n{"answers": []}'):
            with self.assertRaises(StageOutputError):
                decode_final(text)

    def test_actual_old_wrapped_responses(self):
        path = ROOT / 'results/cam_v31_dev50_20261209/predictions_recovered_r2.jsonl'
        rows = [json.loads(line) for line in path.open(encoding='utf-8')]
        for sample in ('ramdocs:test:114', 'ramdocs:test:229'):
            row = next(r for r in rows if r['id'] == sample and r['method'] == 'a0')
            data = decode_final(row['cam_trace']['calls'][-1]['response']['text'])
            validate(data, final_schema({'dataset': 'ramdocs'}, row['cam_trace']['candidate_ids']))
            self.assertGreater(len(data['answers']), 0)

    def test_actual_recovery_cannot_skip_conflict_arbitration(self):
        path = ROOT / 'results/cam_v31_dev50_20261209/predictions_recovered_r2.jsonl'
        with path.open(encoding='utf-8') as source:
            row = next(r for line in source if (r := json.loads(line))['id'] == 'ramdocs:test:174' and r['method'] == 'a1')
        trace = row['cam_trace']
        claims = trace['claims']
        tables = {c['source_id']: c['sentence_table'] for c in [*claims, *trace['recovered_claims']]}
        docs = list({c['source_id']: dict(id=c['source_id'], text=c['text'], title=c['title'], retrieval_score=c['retrieval_score'])
                     for c in [*claims, *trace['recovered_claims']]}.values())
        item = next(c for c in trace['recovered_claims'] if c['answer'] not in {v['answer'] for v in claims})
        recovery = {k: item[k] for k in ('answer', 'statement', 'condition', 'sentence_ids')}
        recovery.update(applicability='applicable', support='supported', verdict='active', reason='original supported recovery')
        data = copy.deepcopy(trace['joint_evidence'])
        data.update(recovered=[recovery], relations=[])
        recovered = materialize_joint(data, claims, docs, tables, recover=True, legacy=True)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]['verdict'], 'uncertain')
        self.assertEqual(data['checks'][-1]['verdict'], 'uncertain')
        self.assertEqual(data['component_audit']['deferred_recoveries'], ['R1'])


if __name__ == "__main__":
    unittest.main()
