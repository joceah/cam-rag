"""Apply CondAmbigQA's published G-Eval rubrics to saved model predictions.

Upstream rubrics and greedy matching:
https://github.com/innovation64/CondAmbigQA/tree/a15dd40916ef03a5d72d3f9d33ddd1c1827ef1b3/experiment_code/core
This command is separate from generation because it makes additional judge calls.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from cam_rag.run import write_summary


class CondAmbigQAJudge:
    def __init__(self, base_url, model_name, api_key):
        # Configuration is explicit; do not read unrelated .env files or send telemetry.
        os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
        os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
        from deepeval.metrics import GEval
        from deepeval.models import OpenAIModel
        from deepeval.test_case import LLMTestCase, SingleTurnParams

        self.test_case = LLMTestCase
        model = OpenAIModel(model=model_name, api_key=api_key, base_url=base_url, temperature=0)
        params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT]
        self.condition = GEval(name="Condition Correctness", evaluation_steps=[
            "Check whether the facts in 'actual condition' contradicts any facts in 'expected condition'.",
            "Heavily penalize omission of critical details in the condition.",
            "Ensure that the condition is clear and unambiguous.",
        ], evaluation_params=params, model=model, async_mode=False)
        self.answer = GEval(name="Answer Correctness", evaluation_steps=[
            "Check whether the facts in 'actual answer' contradicts any facts in 'expected answers'.",
            "Heavily penalize omission of critical details in the answer.",
            "Ensure that the answer directly addresses the question without introducing irrelevant information.",
        ], evaluation_params=params, model=model, async_mode=False)

    def measure(self, metric, prompt, actual, expected):
        metric.measure(self.test_case(input=prompt, actual_output=actual, expected_output=expected))
        return {"score": metric.score, "reason": metric.reason}

    def score(self, row, example):
        prediction = row["prediction"]
        conditional = row["method"] in ("condition_first", "cam_rag")
        used, pairs = set(), []
        if not prediction["parse_error"]:
            for i, branch in enumerate(prediction["answers"]):
                best = None
                for j, reference in enumerate(example["references"]):
                    if j in used:
                        continue
                    answer = self.measure(self.answer, row["prompt"], branch["answer"], reference["answer"])
                    condition = self.measure(self.condition, row["prompt"], " ".join(branch["conditions"]), " ".join(reference["conditions"])) if conditional else {"score": 0.0, "reason": "no-condition baseline"}
                    cited = set(branch["evidence_ids"])
                    citation = len(cited & set(reference["evidence_ids"])) / len(cited) if cited else 0.0
                    combined = (0.3 * condition["score"] + 0.5 * answer["score"] + 0.2 * citation) if conditional else (0.7 * answer["score"] + 0.3 * citation)
                    candidate = {"actual_idx": i, "expected_idx": j, "condition": condition,
                                 "answer": answer, "citation_precision": citation, "combined_score": combined}
                    if best is None or combined > best["combined_score"]:
                        best = candidate
                if best is not None:
                    used.add(best["expected_idx"])
                    pairs.append(best)
        metrics = {
            "geval_answer": mean(p["answer"]["score"] for p in pairs) if pairs else 0.0,
            "citation_precision": mean(p["citation_precision"] for p in pairs) if pairs else 0.0,
            "combined_score": mean(p["combined_score"] for p in pairs) if pairs else 0.0,
        }
        if conditional:
            metrics["geval_condition"] = mean(p["condition"]["score"] for p in pairs) if pairs else 0.0
        return {**row, "metrics": metrics, "judge_pairs": pairs,
                "missing_branches": len(example["references"]) - len(used),
                "extra_branches": max(0, len(prediction["answers"]) - len(used))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--examples", type=Path, default=Path(__file__).resolve().parents[1] / "data/normalized/condambigqa/train.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True, help="Explicit judge endpoint; no default service is contacted")
    parser.add_argument("--judge-model", default="gpt-4o-mini", help="Published judge is gpt-4o-mini; a different model is a custom evaluation")
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--limit", type=int, help="Maximum prediction rows to judge (additional API calls)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    key = os.environ.get(args.api_key_env)
    if not key:
        parser.error(f"Environment variable {args.api_key_env} is unset or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty")
    with args.examples.open(encoding="utf-8") as source:
        examples = {r["id"]: r for r in map(json.loads, source)}
    with args.predictions.open(encoding="utf-8") as source:
        rows = [r for r in map(json.loads, source) if r["dataset"] == "condambigqa"]
    rows = rows[:args.limit]
    if not rows:
        parser.error("No CondAmbigQA predictions to judge")
    judge = CondAmbigQAJudge(args.base_url, args.judge_model, key)
    config = {"judge_model": args.judge_model, "base_url": args.base_url,
              "api_key_env": args.api_key_env, "deepeval": "4.3.6",
              "predictions": str(args.predictions), "examples": str(args.examples),
              "protocol": "upstream-rubrics-and-greedy-pair-means", "records": len(rows)}
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    scored = []
    with (args.output_dir / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for index, row in enumerate(rows, 1):
            result = judge.score(row, examples[row["id"]])
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            scored.append({k: v for k, v in result.items() if k not in ("prompt", "raw_response", "judge_pairs")})
            print(f"{index}/{len(rows)} {row['id']} {row['method']}", flush=True)
    write_summary(scored, args.output_dir)


if __name__ == "__main__":
    main()
