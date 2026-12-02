"""Recover saved output failures offline, then regenerate unresolved rows only."""

import argparse
import copy
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from cam_rag.baselines import PAPER_BASELINES
from cam_rag.client import ChatClient
from cam_rag.evaluate import score
from cam_rag.run import read_examples, write_summary
from cam_rag.structured import parse_structured, prediction_schema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-key-env", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()
    if args.source_dir.resolve() == args.output_dir.resolve():
        parser.error("Recovery output must be a separate directory")
    if min(args.workers, args.max_tokens, args.max_attempts) < 1:
        parser.error("Workers, token budget and attempt count must be positive")
    source_config = json.loads((args.source_dir / "run.json").read_text(encoding="utf-8"))
    if set(source_config["methods"]) & {"cam_rag", *PAPER_BASELINES}:
        parser.error("Recovery accepts single-call baselines only; staged methods and Chain-of-Note need a method rerun")
    examples = {r["id"]: r for r in read_examples([Path(p) for p in source_config["input"]], source_config["limit"], {})}
    key_value = os.environ[args.api_key_env]
    client = ChatClient(source_config["base_url"], source_config["model"], key_value,
                        timeout=300, connection_retries=12, connect_timeout=10)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()) and not args.resume:
        parser.error("Choose an empty output directory or use --resume")
    protocol = {"source_dir": str(args.source_dir.resolve()), "base_url": source_config["base_url"],
                "model": source_config["model"], "max_tokens": args.max_tokens,
                "max_attempts": args.max_attempts, "temperature": 0, "structured_output": True,
                "answer_max_characters": 512, "condition_max_characters": 256,
                "branch_limit": "3 for CondAmbigQA Condition-First, 32 otherwise",
                "parser": "whole-value-or-unambiguous-final-object-v1"}
    metadata = args.output_dir / "recovery_run.json"
    if args.resume and json.loads(metadata.read_text(encoding="utf-8"))["protocol"] != protocol:
        parser.error("Recovery parameters differ from the saved run")
    metadata.write_text(json.dumps({"protocol": protocol, "status": "running"}, indent=2) + "\n", encoding="utf-8")
    recovered, originals = {}, []
    journal = args.output_dir / "recovery.jsonl"
    if args.resume:
        with journal.open(encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                recovered[(entry["row"]["id"], entry["row"]["method"])] = entry
    with (args.source_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["prediction"]["parse_error"]:
                originals.append(row)

    def recover(row):
        example = examples[row["id"]]
        docs = [{"id": i} for i in row["evidence_ids"]]
        pred, operation = parse_structured(row["raw_response"], docs, row["dataset"], row["method"], row["finish_reason"])
        result, attempts = copy.deepcopy(row), []
        if pred["parse_error"]:
            operation = "regenerated"
            schema = prediction_schema(row["dataset"], row["method"], len(docs))
            prompt = row["prompt"] + ("\nReturn one JSON object only, without prose or markdown. "
                                      "Keep answers short and avoid repeating conditions. All answer fields are strings.")
            for attempt in range(args.max_attempts):
                budget = args.max_tokens * (2 if attempt else 1)
                started = time.perf_counter()
                response = client.generate(prompt, budget, json_schema=schema)
                pred, _ = parse_structured(response["text"], docs, row["dataset"], row["method"], response["finish_reason"])
                duration = 1000 * (time.perf_counter() - started)
                attempts.append({"attempt": attempt + 1, "max_tokens": budget, "prompt": prompt,
                                 "json_schema": schema, "response": response, "generation_ms": duration,
                                 "parse_error": pred["parse_error"]})
                result.update({"raw_response": response["text"], "usage": response["usage"],
                               "finish_reason": response["finish_reason"], "prompt": prompt,
                               "generation_ms": duration})
                if not pred["parse_error"]:
                    break
        result.update({"prediction": pred, "metrics": score(example, pred),
                       "recovery": {"source": str(args.source_dir), "operation": operation,
                                    "generation_attempts": len(attempts)}})
        return {"operation": operation, "attempts": attempts, "row": result}

    def progress(status):
        entries = list(recovered.values())
        data = {"status": status, "expected_failures": len(originals), "processed": len(entries),
                "offline_recovered": sum(e["operation"] != "regenerated" and not e["row"]["prediction"]["parse_error"] for e in entries),
                "regenerated": sum(e["operation"] == "regenerated" for e in entries),
                "remaining_errors": sum(bool(e["row"]["prediction"]["parse_error"]) for e in entries)}
        (args.output_dir / "progress.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return data

    pending = [r for r in originals if (r["id"], r["method"]) not in recovered]
    try:
        with journal.open("a" if args.resume else "x", encoding="utf-8", newline="\n") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
            lock = threading.Lock()
            def recover_and_save(row):
                entry = recover(row)
                r = entry["row"]
                with lock:
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    out.flush()
                    recovered[(r["id"], r["method"])] = entry
                    if len(recovered) % 10 == 0:
                        print(json.dumps(progress("running")), flush=True)
            progress("running")
            jobs = set()
            for row in pending:
                jobs.add(pool.submit(recover_and_save, row))
                if len(jobs) >= args.workers * 2:
                    done, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
            for future in jobs:
                future.result()
    except BaseException:
        progress("interrupted")
        raise
    compact = []
    with (args.source_dir / "predictions.jsonl").open(encoding="utf-8") as source, (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for line in source:
            original = json.loads(line)
            row = recovered.get((original["id"], original["method"]), {"row": original})["row"]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            compact.append({**{k: row[k] for k in ("dataset", "subset", "split", "method", "metrics", "finish_reason")},
                            "prediction": {"parse_error": row["prediction"]["parse_error"]}})
    write_summary(compact, args.output_dir)
    status = "complete" if not any(e["row"]["prediction"]["parse_error"] for e in recovered.values()) else "needs_attention"
    result = progress(status)
    metadata.write_text(json.dumps({"protocol": protocol, "status": status, "results": result}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
