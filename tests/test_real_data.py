"""Conformance checks against downloaded data; these are not generation results."""

import copy
import json
import unittest
from pathlib import Path

from cam_rag.evaluate import conditional_evaluator, conditional_metrics, score
from cam_rag.prompts import build_prompt, parse_prediction
from cam_rag.run import read_examples

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/normalized"


def records(relative):
    with (DATA / relative).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


class RealDataTests(unittest.TestCase):
    def test_references_never_enter_prompts(self):
        for file in ("condambigqa/train.jsonl", "conditionalqa/dev.jsonl", "faitheval/inconsistent/test.jsonl"):
            example = next(records(file))
            changed = copy.deepcopy(example)
            changed["references"] = [{"answer": "SHOULD_NEVER_ENTER_THE_PROMPT"}]
            changed["metadata"] = {"source_answers": "SHOULD_NEVER_ENTER_THE_PROMPT"}
            for method in ("flat", "mmr", "condition_first"):
                self.assertEqual(build_prompt(example, example["evidence"][:5], method),
                                 build_prompt(changed, changed["evidence"][:5], method))

    def test_citations_survive_reordering(self):
        example = next(records("condambigqa/train.jsonl"))
        selected = [example["evidence"][7], example["evidence"][1]]
        pred = parse_prediction('{"answers":[{"answer":"test","citations":["Fragment 1","Fragment 2","Fragment 99"]}]}', selected)
        self.assertEqual(pred["answers"][0]["evidence_ids"], ["F8", "F2", "INVALID:Fragment 99"])

    def test_conditionalqa_native_condition_mapping(self):
        example = next(r for r in records("conditionalqa/dev.jsonl")
                       if len(r["references"]) == 1 and r["references"][0]["conditions"])
        ref = example["references"][0]
        positions = {d["id"]: i+1 for i, d in enumerate(example["evidence"])}
        response = {"conditions": [{"condition": " ".join(ref["conditions"]), "answer": ref["answer"],
                                   "condition_citations": [f"Fragment {positions[i]}" for i in ref["condition_evidence_ids"]]}]}
        pred = parse_prediction(json.dumps(response), example["evidence"])
        self.assertEqual(score(example, pred), dict.fromkeys(("EM", "EM_with_conditions", "F1", "F1_with_conditions"), 1.0))
        pred["answers"][0]["condition_evidence_ids"] = []
        metrics = score(example, pred)
        self.assertEqual(metrics["EM"], 1.0)
        self.assertEqual(metrics["EM_with_conditions"], 0.0)

    def test_unanswerable_withheld_and_parse_failure_are_distinct(self):
        example = next(r for r in records("conditionalqa/dev.jsonl") if r["references"] == [])
        empty = parse_prediction('{"answers":[]}', example["evidence"])
        self.assertEqual(score(example, empty)["EM"], 1.0)
        invalid = parse_prediction("invalid JSON", example["evidence"])
        self.assertEqual(score(example, invalid)["EM"], 0.0)
        withheld = next(records("conditionalqa/test.jsonl"))
        self.assertIsNone(score(withheld, empty))

    def test_counterfactual_choice_a_is_not_an_empty_answer(self):
        example = next(r for r in records("faitheval/counterfactual/test.jsonl") if r["references"][0]["aliases"] == ["A"])
        for answer, expected in (("A", 1.0), ("", 0.0), ("B", 0.0)):
            pred = parse_prediction(json.dumps({"answer": answer}), example["evidence"])
            self.assertEqual(score(example, pred)["answer_or_label_EM"], expected)

    def test_real_empty_context_and_missing_corpus_are_distinct(self):
        example = next(r for r in records("faitheval/unanswerable/test.jsonl") if not r["evidence"])
        self.assertEqual(example["evidence_status"], "empty_context")
        pred = parse_prediction('{"answer":"unknown"}', [])
        self.assertEqual(score(example, pred)["strict_keyword_accuracy"], 1.0)
        with self.assertRaisesRegex(ValueError, "no retrieved evidence"):
            list(read_examples([DATA / "situatedqa/temp/dev.jsonl"], 1, {}))

    def test_truncated_output_is_zero_even_when_the_json_is_complete(self):
        example = next(records("faitheval/unanswerable/test.jsonl"))
        pred = parse_prediction('{"answer":"unknown"}', example["evidence"], finish_reason="length")
        self.assertIn("truncated", pred["parse_error"])
        self.assertEqual(score(example, pred)["strict_keyword_accuracy"], 0.0)

    def test_explanation_around_json_from_real_model_response(self):
        example = next(records("faitheval/inconsistent/test.jsonl"))
        # Exact response shape observed from the local Llama service.
        response = '{\n  "answer": "Sky"\n} \nSource: Fragment 1'
        pred = parse_prediction(response, example["evidence"])
        self.assertIsNone(pred["parse_error"])
        self.assertEqual(pred["final_answer"], "Sky")
        self.assertEqual(score(example, pred)["strict_keyword_accuracy"], 0.0)
        ambiguous = parse_prediction('{"answer":"Sky"}\n{"answer":"Hulu"}', example["evidence"])
        self.assertIsNotNone(ambiguous["parse_error"])

    def test_conditionalqa_assignment_matches_official_permutations(self):
        for i, example in enumerate(records("conditionalqa/dev.jsonl")):
            if i == 20:
                break
            refs = example["references"]
            if len(refs) > 3:
                continue
            predicted = [{"answer": r["answer"], "condition_evidence_ids": r["condition_evidence_ids"]} for r in refs]
            if predicted:
                predicted.append(predicted[0])  # Check the native extra-answer penalty.
            native = {d["id"]: d["native_html"] for d in example["evidence"]}
            p = [[r["answer"], [native[k] for k in r["condition_evidence_ids"]]] for r in predicted]
            r = [[r["answer"], r["native_conditions"]] for r in refs]
            expected = conditional_evaluator().compute_metrics(p, r)
            actual = conditional_metrics(example, {"answers": predicted})
            for name, value in zip(("EM", "EM_with_conditions", "F1", "F1_with_conditions"), expected):
                self.assertAlmostEqual(actual[name], value, places=12)


if __name__ == "__main__":
    unittest.main()
