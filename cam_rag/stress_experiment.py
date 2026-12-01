"""Run the configured Exp2 pipeline, preserving checkpoints and hidden Windows workers."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

from cam_rag.runtime import hidden_process_options
from build_data.stress import read_selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-key-env", required=True)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    key = os.environ.get(args.api_key_env)
    if not key:
        parser.error("API key environment variable is unset")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "protocol.json"
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps({"config": str(args.config), "settings": settings,
                                             "status": "initialized"}, indent=2)+"\n", encoding="utf-8")
    def update(**fields):
        value = json.loads(protocol_path.read_text(encoding="utf-8"))
        value.update(fields)
        protocol_path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    # New connections must work before starting a phase; existing main jobs are independent.
    while True:
        health = {}
        for prefix in ("generator", "validator"):
            url = settings[prefix+"_url"].rstrip("/") + "/models"
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.get(url, headers={"Authorization": "Bearer " + key}, timeout=(5, 10))
                models = [m["id"] for m in response.json()["data"]] if response.status_code == 200 else []
                health[prefix] = {"status": response.status_code,
                                  "expected_model_present": settings[prefix+"_model"] in models}
            except requests.RequestException as error:
                health[prefix] = {"connection_error": str(error), "expected_model_present": False}
        if all(v["expected_model_present"] for v in health.values()):
            break
        update(status="waiting_for_new_model_connections", endpoint_health=health)
        print("Waiting for model forwarding:", json.dumps(health), flush=True)
        time.sleep(30)
    update(status="running", endpoint_health=health, failed_phase=None, exit_code=None)
    banks = root / "banks_v3"
    def phase(name, module, arguments, marker=None, resumable=False):
        if marker and marker.exists():
            value = json.loads(marker.read_text(encoding="utf-8"))
            if value.get("status") == "complete":
                print("Already complete:", name, flush=True)
                return
            if resumable:
                arguments = [*arguments, "--resume"]
        update(active_phase=name)
        command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
        with (root/(name+".log")).open("ab") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       **hidden_process_options())
            update(active_pid=process.pid)
            print("Started", name, process.pid, flush=True)
            code = process.wait()
        if code:
            update(status="interrupted", failed_phase=name, exit_code=code)
            raise SystemExit(code)
    prepare = ["prepare", "--config", args.config, "--banks-dir", banks, "--api-key-env", args.api_key_env]
    phase("bank_pilot_v3", "build_data.stress", [*prepare, "--limit-per-dataset", "1"],
          banks/"run.json", resumable=True)
    with (banks/"banks.jsonl").open(encoding="utf-8") as source:
        records = list(map(json.loads, source))
    pilot_ids = {}
    for example in read_selected(settings):
        pilot_ids.setdefault(example["dataset"], example["id"])
    pilot = [r for r in records if r["id"] in pilot_ids.values()]
    if not all(r["accepted"] for r in pilot) or {r["dataset"] for r in pilot} != {"condambigqa", "conditionalqa"}:
        update(status="pilot_quality_rejected", failed_phase="bank_pilot_v3")
        raise ValueError("Pilot quality gate failed; no stress measurements were started")
    pilot_data = root/"pilot_data"
    if not (pilot_data/"manifest.json").exists():
        phase("materialize_pilot", "build_data.stress", ["materialize", "--config", args.config,
              "--banks-dir", banks, "--output-dir", pilot_data])
    smoke_ids = []
    with (pilot_data/"all.jsonl").open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            m = row["stress_metadata"]
            if m["track"] == "clean" or m["target_eta"] == 0.6:
                smoke_ids.append(row["id"])
    smoke_manifest = root/"smoke_ids.json"
    smoke_manifest.write_text(json.dumps({"ids": smoke_ids}, indent=2)+"\n", encoding="utf-8")
    common = ["--pool-size", settings["candidate_pool_size"], "--top-k", settings["top_k"],
              "--device", "cuda", "--base-url", settings["generator_url"],
              "--model", settings["generator_model"], "--api-key-env", args.api_key_env,
              "--timeout", "300", "--connect-timeout", "10", "--connection-retries", "12"]
    for mode in ("baselines", "cam"):
        output = root/("smoke_"+mode)
        method_args = (["--methods", "cam_rag", "--cam-config", settings["cam_config"]]
                       if mode == "cam" else ["--methods", "flat", "mmr", "condition_first", "--max-tokens", "2048"])
        phase("smoke_"+mode, "cam_rag.run", ["--input", pilot_data/"all.jsonl", "--ids-file", smoke_manifest,
              "--output-dir", output, "--workers", "2", *method_args, *common], output/"run.json", resumable=True)
    update(smoke_gate="input/protocol execution only; no performance-based data selection")
    phase("prepare_full_banks", "build_data.stress", prepare, banks/"run.json", resumable=True)
    data = root/"data"
    if not (data/"manifest.json").exists():
        phase("materialize_full", "build_data.stress", ["materialize", "--config", args.config,
              "--banks-dir", banks, "--output-dir", data])
    manifest = json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    update(accepted_queries=len(manifest["accepted_source_ids"]), stress_examples=manifest["rows"])
    for mode in ("baselines", "cam"):
        output = root/mode
        method_args = (["--methods", "cam_rag", "--cam-config", settings["cam_config"]]
                       if mode == "cam" else ["--methods", "flat", "mmr", "condition_first", "--max-tokens", "2048"])
        phase(mode, "cam_rag.run", ["--input", data/"all.jsonl", "--output-dir", output,
              "--workers", "4", *method_args, *common], output/"run.json", resumable=True)
    inputs = root/"judge_inputs.jsonl"
    with inputs.open("w", encoding="utf-8") as out:
        for mode in ("baselines", "cam"):
            with (root/mode/"predictions.jsonl").open(encoding="utf-8") as source:
                for row in map(json.loads, source):
                    if row["dataset"] == "condambigqa":
                        out.write(json.dumps({k: row[k] for k in ("id", "dataset", "subset", "split", "method", "prediction", "metrics")}, ensure_ascii=False)+"\n")
    judge = root/"geval_qwen"
    phase("geval_qwen", "cam_rag.condambigqa_geval", ["--predictions", inputs, "--examples", data/"all.jsonl",
          "--output-dir", judge, "--base-url", settings["validator_url"], "--judge-model", settings["validator_model"],
          "--api-key-env", args.api_key_env, "--compatible-judge", "--disable-thinking", "--aggregation", "whole-output",
          "--judge-max-tokens", "512", "--workers", "8"], judge/"run.json", resumable=True)
    phase("report", "cam_rag.stress_report", ["--examples", data/"all.jsonl", "--predictions",
          root/"baselines/predictions.jsonl", root/"cam/predictions.jsonl", "--judge-predictions", judge/"predictions.jsonl",
          "--output-dir", root/"report"])
    update(status="complete", active_phase="complete", failed_phase=None, exit_code=0)
    print("Exp2 complete", flush=True)


if __name__ == "__main__":
    main()
