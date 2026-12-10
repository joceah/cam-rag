"""Run retrieval baselines and the CAM-RAG method on normalized benchmarks."""

import argparse
import csv
import itertools
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from cam_rag.baselines import PAPER_BASELINES, PROTOCOL_VERSION
from cam_rag.baselines.config import BaselineConfig
from cam_rag.baselines.pipeline import PaperBaselinePipeline
from cam_rag.client import ChatClient, TRUNCATION_RETRY_POLICY
from cam_rag.evaluate import score, summarize
from cam_rag.prompts import build_prompt
from cam_rag.retrieval import DEFAULT_MODEL, DenseRetriever
from cam_rag.structured import PARSER_VERSION, parse_structured

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINES = ("flat", "mmr", "condition_first")
BASELINES = (*DEFAULT_BASELINES, *PAPER_BASELINES)
METHODS = (*BASELINES, "cam_rag")


def read_evidence(path):
    attached = {}
    if path:
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["id"] in attached:
                    raise ValueError(f"Duplicate external evidence id: {row['id']}")
                docs = row["evidence"]
                if not docs or len({d["id"] for d in docs}) != len(docs):
                    raise ValueError(f"Empty or duplicate external passages: {row['id']}")
                if any(not d["text"].strip() for d in docs):
                    raise ValueError(f"Empty passage text: {row['id']}")
                attached[row["id"]] = docs
    return attached


def read_examples(paths, limit, attached, selected_ids=None):
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as source:
            lines = itertools.islice(source, limit) if limit is not None else source
            for line in lines:
                row = json.loads(line)
                if selected_ids is not None and row["id"] not in selected_ids:
                    continue
                if row["id"] in seen:
                    raise ValueError(f"Duplicate input id: {row['id']}")
                seen.add(row["id"])
                if row["evidence_status"] == "missing":
                    if row["id"] not in attached:
                        raise ValueError(f"{row['id']} has no retrieved evidence. Supply --evidence-file (see README).")
                    row["evidence"] = attached[row["id"]]
                    row["evidence_status"] = "attached"
                yield row
    if selected_ids is not None and selected_ids - seen:
        raise ValueError(f"Selected input IDs not found: {sorted(selected_ids - seen)}")


def write_summary(rows, directory):
    summary = summarize(rows)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (directory / "scores.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dataset", "subset", "split", "method", "records", "scored", "parse_errors", "truncated", "metric", "value"])
        for row in summary:
            for metric, value in row["metrics"].items():
                writer.writerow([row[k] for k in ("dataset", "subset", "split", "method", "records", "scored", "parse_errors", "truncated")] + [metric, value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Normalized JSONL files")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory; existing artifacts are never overwritten")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_BASELINES))
    parser.add_argument("--baseline-config", type=Path, default=ROOT / "configs/baselines.json",
                        help="Explicit stage budgets and alignment parameters for paper baselines")
    parser.add_argument("--cam-config", type=Path, help="Explicit CAM-RAG JSON configuration")
    parser.add_argument("--cam-variant", choices=("a0", "a1", "a2", "v2"), default="a1",
                        help="A1 joint (default), A0 flat, A2 verification then arbitration, or V2 legacy tree")
    parser.add_argument("--cam-replay", type=Path, help="Reuse identical successful stage requests from a previous CAM-RAG run")
    parser.add_argument("--limit", type=int, help="First N native records per input file, for smoke runs only")
    parser.add_argument("--ids-file", type=Path, help="Fixed validation manifest containing an ids list")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent generation requests; retrieval stays serial")
    parser.add_argument("--resume", action="store_true", help="Continue the same run, skipping saved id/method pairs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--mmr-lambda", type=float, default=0.5)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL)
    parser.add_argument("--embedding-revision", help="Default BGE model is pinned; custom model revision must be set explicitly if desired")
    parser.add_argument("--device", default="cpu", help="Explicit embedding device (cpu or cuda)")
    parser.add_argument("--evidence-file", type=Path, help="Explicit retrieved passages for records with missing evidence")
    parser.add_argument("--prepare-only", action="store_true", help="Run real retrieval and save prompts without contacting an LLM")
    parser.add_argument("--base-url", default=os.environ.get("CAM_RAG_BASE_URL"), help="OpenAI-compatible API base URL, including /v1 when needed")
    parser.add_argument("--model", default=os.environ.get("CAM_RAG_MODEL"))
    parser.add_argument("--disable-thinking", action="store_true", help="Send chat_template_kwargs.enable_thinking=false to a compatible server for all methods")
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--api-key-env", help="Name of the environment variable containing the API key")
    auth.add_argument("--no-auth", action="store_true", help="Explicitly use an endpoint without authentication")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Baseline output budget; match CAM generation_max_tokens for comparisons")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--connect-timeout", type=float, default=10, help="TCP connection timeout, separate from generation/read timeout")
    parser.add_argument("--connection-retries", type=int, default=0, help="Retry connection failures every 5s; HTTP errors are not retried")
    parser.add_argument("--proxy", help="Explicit HTTP proxy for model API requests; otherwise use system settings")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.connection_retries < 0:
        parser.error("--connection-retries cannot be negative")
    cam_settings = None
    if "cam_rag" in args.methods:
        if args.cam_config is None:
            parser.error("CAM-RAG requires --cam-config configs/cam_rag.json")
        if args.prepare_only:
            parser.error("CAM-RAG requires generation mode")
        if args.workers > 1 and args.methods != ["cam_rag"]:
            parser.error("Concurrent CAM-RAG requires --methods cam_rag without other methods")
        from cam_rag.method.config import CamConfig
        cam_settings = CamConfig.load(args.cam_config)
    if not 1 <= args.top_k <= args.pool_size or not 0 <= args.mmr_lambda <= 1:
        parser.error("Require 1 <= top-k <= pool-size and 0 <= mmr-lambda <= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    baseline_settings = (BaselineConfig.load(args.baseline_config)
                         if any(m in PAPER_BASELINES for m in args.methods) else None)
    api_key = None
    if not args.prepare_only:
        if not args.base_url or not args.model:
            parser.error("Generation requires --base-url and --model (or CAM_RAG_BASE_URL and CAM_RAG_MODEL)")
        if not args.api_key_env and not args.no_auth:
            parser.error("Generation requires --api-key-env NAME or --no-auth")
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env)
            if not api_key:
                parser.error(f"Environment variable {args.api_key_env} is unset or empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()) and not args.resume:
        parser.error("--output-dir must be empty; choose a new directory for this run")
    attached = read_evidence(args.evidence_file)
    selected_ids = None
    if args.ids_file:
        selection = json.loads(args.ids_file.read_text(encoding="utf-8"))["ids"]
        selected_ids = set(selection)
        if not selected_ids or len(selected_ids) != len(selection):
            parser.error("--ids-file must contain nonempty unique IDs")
    # Verify selected inputs before any paid request or model download.
    count = sum(1 for _ in read_examples(args.input, args.limit, attached, selected_ids))
    if not count:
        parser.error("No input examples")
    retriever = DenseRetriever(args.embedding_model, args.embedding_revision, args.device)
    client = None if args.prepare_only else ChatClient(args.base_url, args.model, api_key, args.timeout, args.proxy, args.connection_retries, args.connect_timeout,
                                                     disable_thinking=args.disable_thinking)
    paper_pipeline = None
    if baseline_settings is not None:
        aligner = None
        if "faithful_rag" in args.methods and client is not None:
            from cam_rag.baselines.faithful import FaithfulAligner
            aligner = FaithfulAligner(baseline_settings, args.device)
        paper_pipeline = PaperBaselinePipeline(client, baseline_settings, aligner)
    replay = {}
    if args.cam_replay:
        if cam_settings is None:
            parser.error("--cam-replay requires CAM-RAG")
        prior = json.loads((args.cam_replay / "run.json").read_text(encoding="utf-8"))
        if prior["model"] != args.model or prior["base_url"] != args.base_url:
            parser.error("--cam-replay model and endpoint must match")
        if prior.get("disable_thinking", False) != args.disable_thinking:
            parser.error("--cam-replay thinking mode must match")
        if prior.get("cam_method_version") not in ("v2", "v3.1"):
            parser.error("--cam-replay requires a V2 or V3.1 run")
        if prior.get("client_retry_policy") != TRUNCATION_RETRY_POLICY:
            parser.error("--cam-replay requires the same truncated-response retry policy")
        with (args.cam_replay / "predictions.jsonl").open(encoding="utf-8") as source:
            replay = {r["id"]: r["cam_trace"] for r in map(json.loads, source) if r["method"] == "cam_rag"}
    cam_pipeline = None
    if cam_settings is not None:
        from cam_rag.method.pipeline import CamPipeline
        cam_pipeline = CamPipeline(retriever, client, cam_settings, args.top_k, args.pool_size,
                                   variant=args.cam_variant)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if baseline_settings is not None:
        config["baseline_settings"] = asdict(baseline_settings)
        config["baseline_protocol_version"] = PROTOCOL_VERSION
    else:
        config.pop("baseline_config")
    config["input"] = [str(p) for p in args.input]
    if selected_ids is not None:
        config["selected_ids"] = sorted(selected_ids)
    if cam_settings is not None:
        from cam_rag.method import PROMPT_VERSIONS
        from cam_rag.method.claims import VALIDATION_POLICY
        from cam_rag.method.abduction import NORMALIZATION_POLICY
        from cam_rag.method.generation import CITATION_POLICY
        from cam_rag.method.splitting import SPLIT_POLICY
        config["cam_settings"] = asdict(cam_settings)
        config["cam_method_version"] = "v2" if args.cam_variant == "v2" else "v3.1"
        config["cam_variant"] = args.cam_variant
        config["cam_context_policy"] = ("legacy-top-k" if args.cam_variant == "v2" else "full-candidate-pool-with-claim-local-index")
        config["cam_cluster_pair_policy"] = ("all-clusters-all-claims-original-evidence-v3.1" if args.cam_variant == "a1"
                                              else "joint-top-clusters-by-total-weight-v1")
        config["cam_joint_evidence_max_tokens"] = 4096 if args.cam_variant == "a1" else None
        config["cam_claim_validation_policy"] = VALIDATION_POLICY
        config["cam_abduction_error_policy"] = "per-proposal-stage-output-error-rejection-v1"
        config["cam_abduction_normalization_policy"] = NORMALIZATION_POLICY
        config["cam_split_policy"] = SPLIT_POLICY if args.cam_variant == "v2" else "disabled"
        config["cam_response_parser"] = PARSER_VERSION
        config["cam_prompt_versions"] = dict(PROMPT_VERSIONS)
        if args.cam_variant != "v2":
            config["cam_prompt_versions"]["generation"] = "flat-evidence-index-v3.1"
        if args.cam_variant == "a1":
            config["cam_prompt_versions"]["arbitration"] = "joint-evidence-all-claims-reference-repair-v3.1"
        config["cam_prompt_version"] = (PROMPT_VERSIONS["generation"] if args.cam_variant == "v2"
                                         else "flat-evidence-index-v3.1")
        config["cam_claim_prompt_version"] = PROMPT_VERSIONS["claim_extraction"]
        config["cam_citation_policy"] = (CITATION_POLICY if args.cam_variant == "v2"
                                          else "claim-local-state-index-original-fragments-v3.1")
        config["cam_abduction_prompt_version"] = PROMPT_VERSIONS["abduction"]
        config["cam_replay_policy"] = "identical-stage-prompt-budget-wire-and-validation-schemas"
    config.update({"embedding_revision": retriever.revision, "temperature": 0,
                   "client_retry_policy": TRUNCATION_RETRY_POLICY,
                   "response_parser": PARSER_VERSION,
                   "prompt_version": "conditionalqa-extra-premise-citations-v3",
                   "conditionalqa_alignment": "maximum-weight-assignment-equivalent-to-official-permutations",
                   "examples": count, "mode": "prepared" if args.prepare_only else "generation"})
    filename = "requests.jsonl" if args.prepare_only else "predictions.jsonl"
    scored, completed = [], set()

    def compact(row):
        return {**{k: row[k] for k in ("dataset", "subset", "split", "method", "metrics", "finish_reason")},
                "prediction": {"parse_error": row["prediction"]["parse_error"]}}

    segments = []
    if args.resume:
        previous = json.loads((args.output_dir / "run.json").read_text(encoding="utf-8"))
        # Device and concurrency change execution speed, not the model or prompt budget.
        differences = [k for k, v in config.items() if k not in ("resume", "device", "workers", "connection_retries", "timeout", "connect_timeout", "base_url", "api_key_env")
                       and (previous.get(k, False) if k == "disable_thinking" else previous.get(k)) != v]
        if differences:
            parser.error(f"Resume parameters differ: {', '.join(differences)}")
        with (args.output_dir / filename).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = (row["id"], row["method"])
                if key in completed:
                    raise ValueError(f"Duplicate saved result: {key}")
                completed.add(key)
                if client is not None:
                    scored.append(compact(row))
        segments = previous.get("execution_segments", [{"from_row": 0, "device": previous["device"], "workers": previous["workers"]}])
        for segment in segments:
            segment.setdefault("base_url", previous.get("base_url"))
            segment.setdefault("api_key_env", previous.get("api_key_env"))
    segments.append({"from_row": len(completed), "device": args.device, "workers": args.workers,
                     "base_url": args.base_url, "api_key_env": args.api_key_env,
                     "connection_retries": args.connection_retries, "timeout": args.timeout,
                     "connect_timeout": args.connect_timeout, "transport": "requests-thread-local-keepalive",
                     "torch_threads": __import__("torch").get_num_threads(),
                     "torch_version": str(__import__("torch").__version__),
                     "embedding_dtype": str(next(retriever.model.parameters()).dtype)})
    if cam_settings is not None:
        segments[-1]["cam_local_inference"] = "serialized-with-shared-lock"
    checkpoint_every = 5 if cam_settings is not None else 25
    segments[-1]["checkpoint_every"] = checkpoint_every
    config["execution_segments"] = segments
    config["status"] = "running"
    metadata = args.output_dir / "run.json"
    metadata.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = count * len(args.methods)
    initial = len(completed)
    started = time.perf_counter()
    lock = threading.Lock()

    def checkpoint(status):
        if client is not None:
            write_summary(scored, args.output_dir)
        progress = {"status": status, "completed": len(completed), "expected": total,
                    "parse_errors": sum(bool(r["prediction"]["parse_error"]) for r in scored),
                    "truncated": sum(r["finish_reason"] == "length" for r in scored),
                    "new_records": len(completed) - initial,
                    "elapsed_seconds": round(time.perf_counter() - started, 1)}
        (args.output_dir / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")

    try:
        # Pool exits before the output closes, so in-flight successes are saved on an error.
        with (args.output_dir / filename).open("a" if args.resume else "x", encoding="utf-8", newline="\n") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
            def run_one(example, method, documents, retrieval_ms):
                row = {k: example[k] for k in ("id", "dataset", "subset", "split")}
                row.update({"method": method, "embedding_device": args.device})
                if method == "cam_rag":
                    row.update(cam_pipeline.run(example, replay.get(example["id"])))
                    row["metrics"] = score(example, row["prediction"])
                elif method in PAPER_BASELINES:
                    row.update({"evidence_ids": [d["id"] for d in documents],
                                "retrieval_scores": [d["retrieval_score"] for d in documents],
                                "retrieval_ms": retrieval_ms})
                    if client is None:
                        row.update(paper_pipeline.prepare(example, method, documents, args.max_tokens))
                    else:
                        row.update(paper_pipeline.run(example, method, documents, args.max_tokens))
                        row["metrics"] = score(example, row["prediction"])
                else:
                    prompt = build_prompt(example, documents, method)
                    row.update({"evidence_ids": [d["id"] for d in documents],
                            "embedding_device": args.device,
                            "retrieval_scores": [d["retrieval_score"] for d in documents],
                            "retrieval_ms": retrieval_ms, "prompt": prompt})
                if client is not None and method in DEFAULT_BASELINES:
                    start = time.perf_counter()
                    response = client.generate(prompt, args.max_tokens)
                    row.update({"raw_response": response["text"], "usage": response["usage"],
                                "finish_reason": response["finish_reason"],
                                "generation_attempts": response["attempts"],
                                "llm_calls": response["request_count"],
                                "truncation_retries": response["request_count"] - 1,
                                "generation_ms": 1000 * (time.perf_counter() - start),
                                "prediction": parse_structured(response["text"], documents, example["dataset"], method,
                                                               response["finish_reason"])[0]})
                    row["metrics"] = score(example, row["prediction"])
                with lock:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    completed.add((row["id"], method))
                    if client is not None:
                        scored.append(compact(row))
                    if len(completed) % checkpoint_every == 0:
                        checkpoint("running")
                        print(f"{len(completed)}/{total} saved; latest {row['id']} {method}", flush=True)

            checkpoint("running")
            print(f"Starting {total - initial}/{total} remaining requests with {args.workers} workers", flush=True)
            pending = set()
            for example in read_examples(args.input, args.limit, attached, selected_ids):
                missing = [m for m in args.methods if (example["id"], m) not in completed]
                if not missing:
                    continue
                start = time.perf_counter()
                need_baseline = any(m in BASELINES for m in missing)
                rankings = (retriever.rank(example["query"], example["evidence"], args.top_k, args.pool_size, args.mmr_lambda)
                            if need_baseline and example["evidence"] else dict.fromkeys(BASELINES, []))
                rankings.update({m: rankings["flat"] for m in PAPER_BASELINES})
                retrieval_ms = 1000 * (time.perf_counter() - start)
                for method in missing:
                    if method == "cam_rag" and args.workers == 1:
                        for future in pending:
                            future.result()
                        pending.clear()
                        run_one(example, method, [], 0)
                        continue
                    pending.add(pool.submit(run_one, example, method, rankings.get(method, []), retrieval_ms))
                    if len(pending) >= args.workers * 2:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
            for future in pending:
                future.result()
    except BaseException:
        config["status"] = "interrupted"
        metadata.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        checkpoint("interrupted")
        raise
    checkpoint("complete")
    config["status"] = "complete"
    metadata.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(completed)}/{total} {'prepared prompts' if args.prepare_only else 'predictions'} to {args.output_dir}")


if __name__ == "__main__":
    main()
