"""Frozen RAMDocs dev50 migration; existing methods and explicit task adapters only."""

import argparse
import importlib.util
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import threading
import time

from cam_rag.baselines.config import BaselineConfig
from cam_rag.baselines.faithful import FaithfulAligner
from cam_rag.baselines.madam import load_official, run_madam
from cam_rag.baselines.pipeline import PaperBaselinePipeline
from cam_rag.client import ChatClient
from cam_rag.method import PROMPT_VERSIONS
from cam_rag.method.config import CamConfig
from cam_rag.method.pipeline import CamPipeline
from cam_rag.prompts import build_prompt
from cam_rag.retrieval import DenseRetriever
from cam_rag.structured import parse_structured
from scripts.cam_tree_ablations import select_no_tree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ramdocs_transfer_dev50_20261209"
METHODS = ("standard", "mmr", "madam_rag", "faithful_rag", "astute_rag", "cam_rag", "no_tree")
WRITE_LOCK = threading.Lock()
API_SETTINGS = None
RUN_PHASE = None
REPLAY_CALLS = {}


def load_api_settings():
    text = (ROOT / "api-key.txt").read_text(encoding="utf-8-sig")
    key = re.search(r'^\s*\w*API_KEY\s*[:=：]\s*(.+?)\s*$', text, re.M).group(1).strip().strip('\"\'')
    endpoint = re.search(r'https?://[^\s\x27\x22<>\\]+/chat/completions', text).group(0)
    model = re.search(r'"model"\s*:\s*"([^"]+)"', text).group(1)
    return {"base_url": endpoint.removesuffix("/chat/completions"), "model": model, "api_key": key}


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def append(path, data):
    with WRITE_LOCK, path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(data, ensure_ascii=False) + "\n")


def inference_view(example):
    """Whitelist: annotations, document types and reference answers cannot cross this boundary."""
    return {**{k: example[k] for k in ("id", "dataset", "task", "query", "query_context")},
            "evidence": [{k: d[k] for k in ("id", "title", "text")} for d in example["evidence"]]}


class RecordedClient:
    def __init__(self, example_id, method):
        self.example_id, self.method = example_id, method
        self.calls = []
        self.replayed = 0
        self.replay = defaultdict(list)
        for call in REPLAY_CALLS.get((example_id, method), []):
            key = (call["prompt"], call["max_tokens"], json.dumps(call["schema"], sort_keys=True))
            self.replay[key].append(call["response"])
        self.client = ChatClient(**API_SETTINGS, timeout=600, connect_timeout=15,
                                 request_options={"enable_thinking": False, "frequency_penalty": 0, "top_p": 1})

    def generate(self, prompt, max_tokens=2048, json_schema=None):
        key = (prompt, max_tokens, json.dumps(json_schema, sort_keys=True))
        if self.replay[key]:
            self.replayed += 1
            return {**self.replay[key].pop(0), "transfer_reused": True}
        started = time.perf_counter()
        call = {"id": self.example_id, "method": self.method, "number": len(self.calls) + 1,
                "phase": RUN_PHASE, "prompt": prompt, "max_tokens": max_tokens, "schema": json_schema}
        try:
            result = self.client.generate(prompt, max_tokens, json_schema)
        except Exception as error:
            call.update(error=f"{type(error).__name__}: {error}", latency_ms=1000 * (time.perf_counter() - started))
            call["completed_attempts"] = getattr(error, "completed_attempts", [])
            call["request_count"] = getattr(error, "request_count", 1)
            self.calls.append(call)
            append(OUT / "calls.jsonl", call)
            raise
        call.update(response=result, latency_ms=1000 * (time.perf_counter() - started))
        self.calls.append(call)
        append(OUT / "calls.jsonl", call)
        return result


def summarize_calls(calls):
    responses = [c["response"] for c in calls if "response" in c]
    partial = [a for c in calls for a in c.get("completed_attempts", [])]
    return {"llm_calls": sum(r["request_count"] for r in responses) + sum(c.get("request_count", 1) for c in calls if "error" in c),
            "stage_requests": len(calls),
            "truncation_retries": sum(r["request_count"] - 1 for r in responses),
            "usage": {k: sum(r["usage"].get(k, 0) for r in [*responses, *partial])
                      for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "generation_ms": sum(c["latency_ms"] for c in calls),
            "http_errors": sum("error" in c for c in calls)}


def single_generation(example, documents, method, client):
    prompt = build_prompt(example, documents, "condition_first" if method == "no_tree" else "flat")
    response = client.generate(prompt, 2048)
    prediction, operation = parse_structured(response["text"], documents, example["dataset"],
                                             "condition_first" if method == "no_tree" else "flat",
                                             response["finish_reason"])
    return {"prompt": prompt, "raw_response": response["text"], "prediction": prediction,
            "response_parser": operation, "evidence_ids": [d["id"] for d in documents]}


def main():
    global API_SETTINGS, RUN_PHASE, REPLAY_CALLS
    process_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "smoke", "run", "recover", "faithcheck"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recovery-round", type=int, default=1,
                        help="Separate transport-only recovery view, preserving every earlier round")
    parser.add_argument("--isolated-python-path", action="store_true",
                        help="Exclude unrelated .pth overlays; keep this repository and the specified Python prefix")
    parser.add_argument("--nltk-package-root", type=Path,
                        help="Explicitly reuse an already installed pure-Python NLTK package")
    args = parser.parse_args()
    RUN_PHASE = args.phase if args.phase != "recover" or args.recovery_round == 1 else f"recover:{args.recovery_round}"
    removed_paths = []
    if args.isolated_python_path:
        prefix = Path(sys.executable).parent.resolve()
        removed_paths = [p for p in sys.path if Path(p).resolve() != ROOT and not Path(p).resolve().is_relative_to(prefix)]
        sys.path[:] = [p for p in sys.path if p not in removed_paths]
    if args.nltk_package_root:
        package = args.nltk_package_root / "nltk"
        spec = importlib.util.spec_from_file_location("nltk", package / "__init__.py",
                                                      submodule_search_locations=[str(package)])
        nltk = importlib.util.module_from_spec(spec)
        sys.modules["nltk"] = nltk
        spec.loader.exec_module(nltk)
    API_SETTINGS = load_api_settings()
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_config = BaselineConfig.load(ROOT / "configs/baselines_mining_2048.json")
    cam_config = CamConfig.load(ROOT / "configs/cam_rag.json")
    manifest = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))
    protocol = {"protocol": "ramdocs-transfer-original-algorithms-v1", "date": "2026-12-09",
                "base_url": API_SETTINGS["base_url"], "model": API_SETTINGS["model"],
                "temperature": 0, "disable_thinking": True, "enable_thinking": False,
                "frequency_penalty": 0, "top_p": 1,
                "credential_source": "api-key.txt (runtime only, excluded from Git)",
                "methods": list(METHODS), "manifest": manifest,
                "candidate_policy": "all official documents; original order for standard/paper baselines/MADAM; BGE order inside original CAM",
                "mmr": {"lambda": 0.5, "k": "ceil(number_of_official_documents / 2)", "pool": "all"},
                "cam": asdict(cam_config), "cam_prompt_versions": dict(PROMPT_VERSIONS),
                "cam_budget": "pool_size = top_k = number_of_official_documents, per question",
                "no_tree": "unmodified select_no_tree on shared CAM frontend trace; no excluded filter; no conflict forwarding",
                "baselines": asdict(baseline_config), "final_max_tokens": 2048,
                "madam": {"official_file": "data/raw/ramdocs/run_madam_rag.py", "num_rounds": 3, "max_tokens": 128,
                          "transport_change": "shared ChatClient system message and length-retry-once; native answer list retained"},
                "evaluation": {"matching": "official MADAM normalization, exact normalized string sets; no guessed aliases",
                               "strict_EM": "predicted set equals gold set", "macro_PRF": "mean of per-question set PRF",
                               "wrong_adoption": "adopted labeled wrong answers / all labeled wrong answers; gold-overlapping wrong labels excluded and reported",
                               "minority": "all tied minimum positive correct-document support counts, strictly below maximum; no minority if all tied",
                               "failures": "kept in denominator, empty prediction", "gold": "evaluation only"},
                "source_commit": "d44454c9ebb0bf513d8236a03decc9fb58704cad"}
    path = OUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Frozen protocol differs; do not resume across protocols")
    else:
        path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.phase == "prepare":
        print("Frozen protocol and IDs; no LLM calls")
        return
    examples = [r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl") if r["id"] in manifest["ids"]]
    methods = METHODS[:-1]
    if args.phase == "smoke":
        examples = examples[:2]
    elif args.phase == "faithcheck":
        faith_ids = json.loads((ROOT / "configs/validation_faitheval_inconsistent_50.json").read_text(encoding="utf-8"))["ids"][:3]
        examples = [r for r in read_rows(ROOT / "data/normalized/faitheval/inconsistent/test.jsonl") if r["id"] in faith_ids]
        methods = ("standard", "faithful_rag", "cam_rag")
    examples = [inference_view(e) for e in examples]
    retriever = DenseRetriever(device="cuda")
    aligner = FaithfulAligner(baseline_config, "cuda")
    official = load_official()
    import torch
    import transformers
    import nltk
    (OUT / "environment.json").write_text(json.dumps({
        "python": sys.executable, "python_version": sys.version,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "transformers": transformers.__version__,
        "nltk": nltk.__version__, "nltk_package": nltk.__file__,
        "isolated_python_path": args.isolated_python_path, "excluded_overlay_paths": removed_paths,
        "bge_model": retriever.model_name, "bge_revision": retriever.revision,
        "bge_dtype": str(next(retriever.model.parameters()).dtype),
        "bge_device": str(next(retriever.model.parameters()).device),
        "faithful_embedding_dtype": str(next(aligner.model.parameters()).dtype),
        "downloads": "HF_HUB_OFFLINE=1; existing BGE/MiniLM/Punkt resources reused"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_path = OUT / "predictions.jsonl"
    if args.phase == "recover":
        if args.recovery_round > 1:
            previous = "predictions_recovered.jsonl" if args.recovery_round == 2 else f"predictions_recovered_r{args.recovery_round-1}.jsonl"
            predictions_path = OUT / previous
        original = read_rows(predictions_path)
        direct = {(r["id"], r["method"]) for r in original
                  if any(code in (r["prediction"]["parse_error"] or "") for code in ("HTTP 429", "HTTP 503"))}
        downstream = {(r["id"], "no_tree") for r in original if r["method"] == "no_tree"
                      and r["prediction"]["parse_error"] and (r["id"], "cam_rag") in direct}
        eligible = direct | downstream
        recovery = {"basis": "all HTTP429/503 results plus missing NoTree dependencies; no model-output failures are retried",
                    "workers": args.workers, "eligible": sorted([list(k) for k in eligible]),
                    "original": predictions_path.name + " (unchanged)", "replay": "reuse completed responses in exact prompt/budget/schema order",
                    "remaining_failures": "keep in denominator; no selection by answer correctness"}
        suffix = "" if args.recovery_round == 1 else f"_r{args.recovery_round}"
        (OUT / f"recovery_protocol{suffix}.json").write_text(json.dumps(recovery, ensure_ascii=False, indent=2), encoding="utf-8")
        predictions_path = OUT / f"predictions_recovered{suffix}.jsonl"
        if not predictions_path.exists():
            for r in original:
                if (r["id"], r["method"]) not in eligible:
                    append(predictions_path, r)
        REPLAY_CALLS = defaultdict(list)
        for call in read_rows(OUT / "calls.jsonl"):
            if (call["id"], call["method"]) in eligible and "response" in call:
                REPLAY_CALLS[call["id"], call["method"]].append(call)
    existing = {(r["id"], r["method"]): r for r in read_rows(predictions_path)}
    # Precompute only the original retriever's candidates/scores. No annotations are available here.
    retrievals = {}
    for e in examples:
        n = len(e["evidence"])
        candidates, vectors = retriever.candidate_pool(e["query"], e["evidence"], n)
        ranked = retriever.rank(e["query"], e["evidence"], top_k=math.ceil(n / 2), pool_size=n, mmr_lambda=0.5)
        retrievals[e["id"]] = (candidates, vectors, ranked["mmr"])

    class CachedRetriever:
        def candidate_pool(self, query, evidence, pool_size):
            candidates, vectors, _ = retrievals[next(e["id"] for e in examples if e["query"] == query and e["evidence"] == evidence)]
            return candidates, vectors

        def encode_texts(self, texts):
            with encoding_lock:
                return retriever.encode_texts(texts)

    encoding_lock = threading.Lock()

    def execute(example, method):
        started = time.perf_counter()
        client = RecordedClient(example["id"], method)
        row = {"id": example["id"], "dataset": example["dataset"], "method": method,
               "candidate_ids": [d["id"] for d in example["evidence"]]}
        try:
            if method in ("standard", "mmr"):
                docs = example["evidence"] if method == "standard" else retrievals[example["id"]][2]
                row.update(single_generation(example, docs, method, client))
            elif method in ("faithful_rag", "astute_rag"):
                row.update(PaperBaselinePipeline(client, baseline_config, aligner).run(example, method, example["evidence"], 2048))
                row["evidence_ids"] = [d["id"] for d in example["evidence"]]
            elif method == "madam_rag":
                row.update(run_madam(official, example, client))
            else:
                n = len(example["evidence"])
                row.update(CamPipeline(CachedRetriever(), client, cam_config, n, n).run(example))
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}",
                       prediction={"answers": [], "final_answer": "", "parse_error": str(error)}, evidence_ids=[])
        row.update(summarize_calls(client.calls), replayed_stage_responses=client.replayed,
                   total_ms=1000 * (time.perf_counter() - started))
        append(predictions_path, row)
        print(example["id"], method, "error" if row["prediction"]["parse_error"] else "complete", row["llm_calls"], flush=True)
        return row

    jobs = [(e, m) for e in examples for m in methods if (e["id"], m) not in existing]
    segment_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(execute, e, m) for e, m in jobs]):
            row = future.result()
            existing[row["id"], row["method"]] = row
    # Reuse CAM's extraction/clustering/abduction, exactly as the historical NoTree diagnostic.
    def execute_no_tree(e):
        source = existing[e["id"], "cam_rag"]
        client = RecordedClient(e["id"], "no_tree")
        row = {"id": e["id"], "dataset": e["dataset"], "method": "no_tree",
               "candidate_ids": [d["id"] for d in e["evidence"]]}
        started = time.perf_counter()
        try:
            trace = source["cam_trace"]
            docs, selection = select_no_tree(trace, e, len(e["evidence"]))
            row.update(single_generation(e, docs, "no_tree", client), selection=selection,
                       shared_frontend=summarize_calls([{"response": c["response"], "latency_ms": c["latency_ms"]}
                                                       for c in trace["calls"] if c["stage"] != "tree_generation"]))
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}", evidence_ids=[],
                       prediction={"answers": [], "final_answer": "", "parse_error": str(error)})
        row.update(summarize_calls(client.calls), replayed_stage_responses=client.replayed,
                   total_ms=1000 * (time.perf_counter() - started))
        append(predictions_path, row)
        print(e["id"], "no_tree", "error" if row["prediction"]["parse_error"] else "complete", row["llm_calls"], flush=True)
        return row

    no_tree_jobs = [e for e in examples if (e["id"], "no_tree") not in existing]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(execute_no_tree, e) for e in no_tree_jobs]):
            future.result()
    append(OUT / "segments.jsonl", {"phase": RUN_PHASE, "workers": args.workers, "jobs": len(jobs),
                                  "elapsed_s": time.perf_counter() - segment_start,
                                  "main_elapsed_s": time.perf_counter() - process_start})


if __name__ == "__main__":
    main()
