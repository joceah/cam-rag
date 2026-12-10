"""CAM-RAG V3.1 reliability smoke runner; never modifies the frozen dev50 results."""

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
from cam_rag.transfer import RecordedClient, append, inference_view, load_api_settings, read_rows, summarize_calls
import cam_rag.transfer as transfer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cam_v31_reliability_20261210"
HIST_OUT = ROOT / "results/ramdocs_transfer_dev50_20261209"
SMOKE_IDS = ["ramdocs:test:3", "ramdocs:test:110", "ramdocs:test:174", "ramdocs:test:445"]
METHODS = ("a0", "a1")


def examples(phase):
    manifest = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))
    wanted = set(SMOKE_IDS if phase.endswith("smoke") else manifest["ids"])
    return [inference_view(r) for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl") if r["id"] in wanted]


class FrontendReplayOnlyClient(RecordedClient):
    def generate(self, prompt, max_tokens=2048, json_schema=None):
        if not prompt.startswith(("Joint Evidence Arbitration.", "Question:")):
            raise RuntimeError("Historical frontend replay missed; new extraction/abduction is forbidden")
        return super().generate(prompt, max_tokens, json_schema)


def protocol(base, phase):
    return {"protocol": "cam-rag-v3.1-reliability-1", "phase": phase, "smoke_ids": SMOKE_IDS,
            "methods": list(METHODS), "historical_replay": str(HIST_OUT), "same_original_evidence": True,
            "gold_not_in_inference": True, "a0": "legacy abduction replay; new flat output contract",
            "a1": "joint keyed checks; local component audit; no tree", "a2": "not implemented",
            "recover_claims": base.recover_claims, "final_max_tokens": 2048,
            "a1_joint_evidence_max_tokens": 4096, "temperature": 0, "top_p": 1,
            "enable_thinking": False, "cam_config": asdict(base), "model": transfer.API_SETTINGS["model"],
            "base_url": transfer.API_SETTINGS["base_url"]}


def run(phase, workers, isolated=False):
    from cam_rag.v31_experiment import historical_rows
    if isolated:
        prefix = Path(sys.executable).parent.resolve()
        sys.path[:] = [p for p in sys.path if Path(p).resolve() == ROOT or Path(p).resolve().is_relative_to(prefix)]
    started_wall = time.perf_counter()
    methods = ("a2",) if phase.startswith("a2") else METHODS
    transfer.OUT = OUT
    transfer.API_SETTINGS = load_api_settings()
    transfer.RUN_PHASE = "reliability-" + phase
    OUT.mkdir(parents=True, exist_ok=True)
    base = CamConfig.load(ROOT / "configs/cam_rag.json")
    p = OUT / ("protocol_a2.json" if methods == ("a2",) else "protocol_reliability1.json")
    frozen = protocol(base, "smoke")
    if methods == ("a2",):
        frozen.update(methods=["a2"], a2="verification-then-conflict-a2-1", recover_claims=False)
    if p.exists() and json.loads(p.read_text(encoding="utf-8")) != frozen:
        raise ValueError("Frozen reliability protocol differs")
    p.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    historical = historical_rows()
    transfer.REPLAY_CALLS = {}
    for call in read_rows(HIST_OUT / "calls.jsonl"):
        if "response" in call:
            transfer.REPLAY_CALLS.setdefault((call["id"], call["method"]), []).append(call)
    retriever = DenseRetriever(device="cuda")
    configs = {"a0": replace(base, generation_max_tokens=2048),
               "a1": replace(base, generation_max_tokens=2048, abduction_max_tokens=4096),
               "a2": replace(base, generation_max_tokens=2048, abduction_max_tokens=4096)}
    path = OUT / ("predictions_a2.jsonl" if methods == ("a2",) else "predictions.jsonl")
    existing = {(r["id"], r["method"]): r for r in read_rows(path)}
    if phase.endswith("run"):
        smoke = [existing.get((i, m)) for i in SMOKE_IDS for m in methods]
        if any(r is None or r["prediction"]["parse_error"] or
               (r["method"] in ("a1", "a2") and not r.get("cam_trace", {}).get("arbitration_success")) for r in smoke):
            raise ValueError("Fixed smoke must pass final format and complete arbitration before dev50")
    import torch
    (OUT / "environment.json").write_text(json.dumps({
        "python": sys.executable, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "bge_model": retriever.model_name,
        "bge_revision": retriever.revision, "bge_device": str(retriever.model.device),
        "bge_dtype": str(next(retriever.model.parameters()).dtype),
        "isolated_python_path": isolated}, indent=2), encoding="utf-8")

    def execute(example, method):
        started = time.perf_counter()
        client = FrontendReplayOnlyClient(example["id"], method)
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
        append(path, row)
        return row

    jobs = [(e, m) for e in examples(phase) for m in methods if (e["id"], m) not in existing]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [future.result() for future in as_completed([pool.submit(execute, e, m) for e, m in jobs])]
    append(OUT / "segments.jsonl", {"phase": phase, "workers": workers, "jobs": len(jobs),
                                           "elapsed_s": time.perf_counter() - started_wall})
    print(json.dumps({"rows": len(rows), "path": str(path)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "run", "a2-smoke", "a2-run"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--isolated-python-path", action="store_true")
    args = parser.parse_args()
    run(args.phase, args.workers, args.isolated_python_path)


if __name__ == "__main__":
    main()
