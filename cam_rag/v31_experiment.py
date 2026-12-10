"""CAM-RAG V3.1 controlled A0/A1 runner with historical trace replay."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from cam_rag.method.config import CamConfig
from cam_rag.method.pipeline import CamPipeline
from cam_rag.retrieval import DenseRetriever
from cam_rag.transfer import (RecordedClient, append,
                              inference_view, load_api_settings, read_rows, summarize_calls)
import cam_rag.transfer as transfer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cam_v31_dev50_20261209"
HIST_OUT = ROOT / "results/ramdocs_transfer_dev50_20261209"
METHODS = ("a0", "a1")


def historical_rows():
    paths = [HIST_OUT / "predictions_recovered_r2.jsonl", HIST_OUT / "predictions_recovered.jsonl",
             HIST_OUT / "predictions.jsonl"]
    merged = {}
    for path in paths[::-1]:
        for row in read_rows(path):
            if row["method"] == "cam_rag":
                merged[row["id"]] = row
    return merged


def examples_for(phase):
    manifest = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))
    rows = [r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl") if r["id"] in manifest["ids"]]
    if phase == "smoke":
        rows = rows[:2]
    if phase == "faithcheck":
        ids = json.loads((ROOT / "configs/validation_faitheval_inconsistent_50.json").read_text(encoding="utf-8"))["ids"][:3]
        rows = [r for r in read_rows(ROOT / "data/normalized/faitheval/inconsistent/test.jsonl") if r["id"] in ids]
    return [inference_view(r) for r in rows]


def run(phase, workers, isolated=False, recovery_round=2, limit=None):
    wall_start = time.perf_counter()
    global OUT
    transfer.OUT = OUT
    transfer.API_SETTINGS = load_api_settings()
    transfer.RUN_PHASE = phase
    if isolated:
        prefix = Path(sys.executable).parent.resolve()
        sys.path[:] = [p for p in sys.path if Path(p).resolve() == ROOT or Path(p).resolve().is_relative_to(prefix)]
    OUT.mkdir(parents=True, exist_ok=True)
    examples = examples_for(phase)
    if limit is not None:
        examples = examples[:limit]
    historical = historical_rows()
    prediction_path = OUT / "predictions_recovered_r2.jsonl"
    original_rows = {}
    for name in ("predictions.jsonl", "predictions_recovered.jsonl", prediction_path.name):
        for row in read_rows(OUT / name):
            original_rows[row["id"], row["method"]] = row
    transfer.REPLAY_CALLS = {}
    for call in read_rows(OUT / "calls.jsonl"):
        if "response" in call:
            transfer.REPLAY_CALLS.setdefault((call["id"], call["method"]), []).append(call)
    def transport_failure(row):
        error = str(row.get("error") or "") + " " + str(row.get("prediction", {}).get("parse_error") or "")
        return any(token in error for token in ("HTTP 429", "HTTP 503", "ConnectionError", "Timeout", "NameResolutionError", "Max retries exceeded"))
    def needs_reference_repair(row):
        calls = row.get("cam_trace", {}).get("calls", [])
        return (row["method"] == "a1" and row["prediction"]["parse_error"] and calls
                and calls[-1]["stage"] == "joint_evidence_arbitration")
    existing = {k: v for k, v in original_rows.items()
                if not transport_failure(v) and not needs_reference_repair(v)}
    saved = {(r["id"], r["method"]) for r in read_rows(prediction_path)}
    for key, row in existing.items():
        if key not in saved:
            append(prediction_path, row)
    base = CamConfig.load(ROOT / "configs/cam_rag.json")
    manifest = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))
    protocol = {"protocol": "cam-rag-v3.1-a0-a1", "methods": list(METHODS),
        "historical_replay": str(HIST_OUT), "dev50_manifest": manifest, "faithcheck_n": 3,
        "same_original_evidence": True, "gold_not_in_inference": True,
        "final_max_tokens": 2048, "a1_joint_evidence_max_tokens": 4096,
        "cam_config": asdict(base),
        "recovery": "transport failures; initial joint structural failures receive the generic reference repair; final-output failures retained",
        "arbitration": "one joint request plus one structural/reference repair on validation failure; no gold; initial responses replayed",
        "temperature": 0, "top_p": 1, "enable_thinking": False,
        "model": transfer.API_SETTINGS["model"], "base_url": transfer.API_SETTINGS["base_url"]}
    protocol["revision"] = 3
    protocol_path = OUT / "protocol_revision3.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Frozen V3.1 revision-3 protocol differs; do not resume across protocols")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    if phase == "prepare":
        print("protocol prepared; no LLM calls")
        return
    retriever = DenseRetriever(device="cuda")
    import torch
    (OUT / "environment.json").write_text(json.dumps({
        "python": sys.executable, "python_version": sys.version, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "bge_model": retriever.model_name, "bge_revision": retriever.revision,
        "bge_dtype": str(next(retriever.model.parameters()).dtype),
        "bge_device": str(next(retriever.model.parameters()).device), "isolated_python_path": isolated,
        "downloads": "offline; existing model only"}, ensure_ascii=False, indent=2), encoding="utf-8")
    configs = {"a0": replace(base, generation_max_tokens=2048),
               "a1": replace(base, generation_max_tokens=2048, abduction_max_tokens=4096)}
    # Historical trace is the frozen extraction source for both variants.
    def execute(example, method):
        started = time.perf_counter()
        client = RecordedClient(example["id"], method)
        row = {"id": example["id"], "dataset": example["dataset"], "method": method,
               "candidate_ids": [d["id"] for d in example["evidence"]]}
        try:
            source = historical[example["id"]]
            result = CamPipeline(retriever, client, configs[method], len(example["evidence"]),
                                 len(example["evidence"]), variant=method).run(example, replay=source["cam_trace"])
            row.update(result)
        except Exception as error:
            row.update(error=f"{type(error).__name__}: {error}", evidence_ids=[],
                       prediction={"answers": [], "final_answer": "", "parse_error": str(error)})
        row.update(summarize_calls(client.calls), replayed_stage_responses=client.replayed,
                   total_ms=1000 * (time.perf_counter() - started))
        append(prediction_path, row)
        return row
    jobs = [(e, m) for e in examples for m in METHODS if (e["id"], m) not in existing]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(execute, e, m) for e, m in jobs]):
            row = future.result()
            existing[row["id"], row["method"]] = row
    append(OUT / "segments.jsonl", {"phase": phase, "workers": workers, "jobs": len(jobs),
                                     "prediction_view": prediction_path.name, "recovery_round": recovery_round,
                                     "elapsed_s": time.perf_counter() - wall_start})
    print(json.dumps({"phase": phase, "jobs": len(jobs), "rows": len(existing)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "smoke", "run", "recover", "faithcheck"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--isolated-python-path", action="store_true")
    parser.add_argument("--recovery-round", type=int, choices=(2,), default=2,
                        help="Current revision-3 view; earlier views remain preserved")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.phase, args.workers, args.isolated_python_path, args.recovery_round, args.limit)


if __name__ == "__main__":
    main()
