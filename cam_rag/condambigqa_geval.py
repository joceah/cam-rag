"""Apply CondAmbigQA's published G-Eval rubrics to saved model predictions.

Upstream rubrics and greedy matching:
https://github.com/innovation64/CondAmbigQA/tree/a15dd40916ef03a5d72d3f9d33ddd1c1827ef1b3/experiment_code/core
This command is separate from generation because it makes additional judge calls.
"""

import argparse
import copy
import json
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from cam_rag.run import write_summary


class CondAmbigQAJudge:
    def __init__(self, base_url, model_name, api_key, compatible=False, aggregation="upstream-pairs",
                 max_tokens=512, record_call=None, disable_thinking=False):
        # Configuration is explicit; do not read unrelated .env files or send telemetry.
        os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
        os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
        from deepeval.metrics import GEval
        from deepeval.models import OpenAIModel
        from deepeval.test_case import LLMTestCase, SingleTurnParams
        import httpx

        class RecordedOpenAIModel(OpenAIModel):
            def generate_raw_response(model_self, prompt, top_logprobs=20, audio=None):
                response, cost = super().generate_raw_response(prompt, top_logprobs, audio)
                if record_call:
                    record_call(prompt, response, self.current_metric)
                if response.choices[0].finish_reason != "stop":
                    raise ValueError("G-Eval judge response did not finish normally; raw response was saved")
                if not response.choices[0].logprobs:
                    raise ValueError("G-Eval judge did not return the requested logprobs")
                return response, cost

        self.test_case = LLMTestCase
        self.aggregation = aggregation
        schema = {"type": "object", "properties": {
            "reason": {"type": "string", "maxLength": 1000},
            "score": {"type": "integer", "minimum": 0, "maximum": 10}},
            "required": ["reason", "score"], "additionalProperties": False}
        options = {"cost_per_input_token": 0, "cost_per_output_token": 0} if compatible else {}
        generation_kwargs = {"max_tokens": max_tokens, "response_format": {"type": "json_schema",
            "json_schema": {"name": "geval_reason_score", "strict": True, "schema": schema}}}
        if disable_thinking:
            generation_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        model = RecordedOpenAIModel(model=model_name, api_key=api_key, base_url=base_url, temperature=0,
            generation_kwargs=generation_kwargs,
            http_client=httpx.Client(trust_env=False), **options)
        if compatible:
            # Explicit capability declaration, after probing this custom endpoint.
            # Do not change DeepEval's shared model registry.
            model.model_data = copy.copy(model.model_data)
            model.model_data.supports_log_probs = True
            model.model_data.max_log_probs = 20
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
        self.current_metric = metric.name
        metric.measure(self.test_case(input=prompt, actual_output=actual, expected_output=expected), _show_indicator=False)
        return {"score": metric.score, "reason": metric.reason}

    def score(self, row, example):
        prediction = row["prediction"]
        conditional = row["method"] in ("condition_first", "cam_rag")
        if self.aggregation == "whole-output":
            prompt = (example["query"] + "\nEvaluate the COMPLETE set of returned branches. "
                      "Account for missing relevant information and extra irrelevant branches, "
                      "while allowing semantically equivalent wording.")
            actual = [{"condition": " ".join(p["conditions"]), "answer": p["answer"]}
                      for p in prediction["answers"]]
            expected = [{"condition": " ".join(r["conditions"]), "answer": r["answer"]}
                        for r in example["references"]]
            answer = condition = {"score": 0.0, "reason": "missing or invalid prediction"}
            if not prediction["parse_error"] and actual:
                answer = self.measure(self.answer, prompt, json.dumps(actual, ensure_ascii=False),
                                      json.dumps(expected, ensure_ascii=False))
                if conditional:
                    condition = self.measure(self.condition, prompt,
                        json.dumps([p["condition"] for p in actual], ensure_ascii=False),
                        json.dumps([r["condition"] for r in expected], ensure_ascii=False))
            return {**row, "metrics": {"geval_answer": answer["score"], "geval_condition": condition["score"]},
                    "judge_whole": {"answer": answer, "condition": condition},
                    "output_branches": len(actual), "reference_branches": len(expected),
                    "missing_branches": max(0, len(expected) - len(actual)),
                    "extra_branches": max(0, len(actual) - len(expected))}
        used, pairs = set(), []
        if not prediction["parse_error"]:
            for i, branch in enumerate(prediction["answers"]):
                best = None
                for j, reference in enumerate(example["references"]):
                    if j in used:
                        continue
                    answer = self.measure(self.answer, example["query"], branch["answer"], reference["answer"])
                    condition = self.measure(self.condition, example["query"], " ".join(branch["conditions"]), " ".join(reference["conditions"])) if conditional else {"score": 0.0, "reason": "no-condition baseline"}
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
    parser.add_argument("--compatible-judge", action="store_true", help="Custom endpoint verified to support JSON Schema and top-20 logprobs")
    parser.add_argument("--disable-thinking", action="store_true", help="Send chat_template_kwargs.enable_thinking=false to a compatible vLLM judge")
    parser.add_argument("--aggregation", choices=("upstream-pairs", "whole-output"), default="upstream-pairs")
    parser.add_argument("--judge-max-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum prediction rows to judge (additional API calls)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1 or args.judge_max_tokens < 1:
        parser.error("--workers and --judge-max-tokens must be positive")
    key = os.environ.get(args.api_key_env)
    if not key:
        parser.error(f"Environment variable {args.api_key_env} is unset or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()) and not args.resume:
        parser.error("--output-dir must be empty")
    with args.examples.open(encoding="utf-8") as source:
        examples = {r["id"]: r for r in map(json.loads, source)}
    with args.predictions.open(encoding="utf-8") as source:
        rows = [r for r in map(json.loads, source) if r["dataset"] == "condambigqa"]
    rows = rows[:args.limit]
    if not rows:
        parser.error("No CondAmbigQA predictions to judge")
    config = {"judge_model": args.judge_model, "base_url": args.base_url,
              "api_key_env": args.api_key_env, "deepeval": version("deepeval"),
              "predictions": str(args.predictions), "examples": str(args.examples),
              "protocol": "upstream-rubrics-query-only-" + args.aggregation, "records": len(rows),
              "compatible_judge": args.compatible_judge, "judge_max_tokens": args.judge_max_tokens,
              "top_logprobs": 20, "temperature": 0, "workers": args.workers,
              "chat_template_kwargs": {"enable_thinking": False} if args.disable_thinking else None,
              "custom_judge_cost": "not estimated; zero prices supplied only for DeepEval adapter" if args.compatible_judge else "native prices",
              "status": "running"}
    completed, scored = set(), []
    if args.resume:
        previous = json.loads((args.output_dir / "run.json").read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in config.items() if k not in ("status", "workers")):
            parser.error("Resume judge protocol or inputs differ")
        with (args.output_dir / "predictions.jsonl").open(encoding="utf-8") as source:
            for result in map(json.loads, source):
                completed.add((result["id"], result["method"]))
                scored.append({k: result[k] for k in ("dataset", "subset", "split", "method", "metrics")})
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    local, lock = threading.local(), threading.Lock()

    def checkpoint(status):
        write_summary(scored, args.output_dir)
        (args.output_dir / "progress.json").write_text(json.dumps({"status": status,
            "completed": len(completed), "expected": len(rows)}, indent=2) + "\n", encoding="utf-8")

    mode = "a" if args.resume else "x"
    try:
        with (args.output_dir / "predictions.jsonl").open(mode, encoding="utf-8", newline="\n") as out, \
             (args.output_dir / "judge_requests.jsonl").open(mode, encoding="utf-8", newline="\n") as raw, \
             ThreadPoolExecutor(max_workers=args.workers) as pool:
            def record_call(prompt, response, metric_name):
                data = response.model_dump(exclude_none=True)
                # Preserve all generated tokens, and alternatives at numeric positions used for score weighting.
                for choice in data["choices"]:
                    for token in choice.get("logprobs", {}).get("content", []):
                        if not token["token"].strip().isdigit():
                            token.pop("top_logprobs", None)
                with lock:
                    raw.write(json.dumps({"id": local.current_id, "method": local.current_method,
                                          "metric": metric_name, "prompt": prompt, "response": data}, ensure_ascii=False) + "\n")
                    raw.flush()

            def run_one(row):
                local.current_id, local.current_method = row["id"], row["method"]
                if not hasattr(local, "judge"):
                    local.judge = CondAmbigQAJudge(args.base_url, args.judge_model, key,
                        args.compatible_judge, args.aggregation, args.judge_max_tokens, record_call,
                        disable_thinking=args.disable_thinking)
                result = local.judge.score(row, examples[row["id"]])
                with lock:
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out.flush()
                    completed.add((row["id"], row["method"]))
                    scored.append({k: result[k] for k in ("dataset", "subset", "split", "method", "metrics")})
                    if len(completed) % 5 == 0:
                        checkpoint("running")
                    print(f"{len(completed)}/{len(rows)} {row['id']} {row['method']}", flush=True)

            checkpoint("running")
            pending = set()
            for row in rows:
                if (row["id"], row["method"]) in completed:
                    continue
                if args.workers == 1:
                    run_one(row)
                    continue
                pending.add(pool.submit(run_one, row))
                if len(pending) >= 2 * args.workers:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
            for future in pending:
                future.result()
    except BaseException:
        config["status"] = "interrupted"
        (args.output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        checkpoint("interrupted")
        raise
    config["status"] = "complete"
    (args.output_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    checkpoint("complete")


if __name__ == "__main__":
    main()
