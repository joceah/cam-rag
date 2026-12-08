"""Oracle Condition Tree diagnostic runner.

Stage ``prepare`` is intentionally blind: it exposes only source passages and
the upstream accepted Claim material needed by independent tree builders.
Generation/evaluation stages are added after blind plans are frozen.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import sys
from datetime import datetime, timezone


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
IDS_PATH = ROOT / "configs" / "diagnostic_condambigqa_split_first50_20261205.json"
TRACE_PATH = ROOT / "results" / "condambigqa_split_first50_evidence_condition_qwen3_8b_20261207" / "predictions.jsonl"
TRAIN_PATH = ROOT / "data" / "normalized" / "condambigqa" / "train.jsonl"
BASE_OUT = ROOT / "results" / "oracle_condition_tree_fixed50_20261208"

SENTENCE_END = re.compile(r'''[.!?]+["'”’»)\]]*(?=\s|$)''')
ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e)\.$", re.I)
INITIALS = re.compile(r"\b(?:[A-Z]\.)+$")


def split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(text):
        prefix = text[: match.start() + 1]
        if text[match.start()] == "." and (ABBREVIATION.search(prefix) or INITIALS.search(prefix)):
            continue
        sentence = text[start : match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def sentence_table(documents: list[dict]) -> dict[str, dict[str, str]]:
    return {
        doc["id"]: {
            f"P{p}-S{s}": sentence
            for s, sentence in enumerate(split_sentences(doc["text"]), 1)
        }
        for p, doc in enumerate(documents, 1)
    }


def load_jsonl(path: pathlib.Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {row["id"]: row for row in map(json.loads, handle)}


def choose_output() -> pathlib.Path:
    if not BASE_OUT.exists():
        return BASE_OUT
    n = 2
    while (ROOT / "results" / f"oracle_condition_tree_fixed50_20261208_{n}").exists():
        n += 1
    return ROOT / "results" / f"oracle_condition_tree_fixed50_20261208_{n}"


def prepare(out: pathlib.Path) -> None:
    ids = json.loads(IDS_PATH.read_text(encoding="utf-8"))["ids"]
    traces = load_jsonl(TRACE_PATH)
    train = load_jsonl(TRAIN_PATH)
    rows = []
    for qid in ids:
        source = train[qid]
        trace = traces[qid]["cam_trace"]
        docs_by_id = {doc["id"]: doc for doc in source["evidence"]}
        docs = [docs_by_id[doc_id] for doc_id in trace["candidate_ids"]]
        tables = sentence_table(docs)
        claims = []
        for claim in trace["claims"]:
            claims.append({
                key: claim[key]
                for key in ("id", "source_id", "condition", "answer", "statement",
                            "sentence_ids", "support_span", "sentence_table")
            })
        excluded = trace.get("excluded", [])
        excluded_ids = [item["claim_id"] for item in excluded]
        clusters = {}
        for cluster in trace.get("answer_clusters", []):
            for claim_id in cluster.get("claim_ids", []):
                clusters[claim_id] = cluster["id"]
        rows.append({
            "id": qid,
            "query": source["query"],
            "dataset": source["dataset"],
            "subset": source["subset"],
            "split": source["split"],
            "query_context": source.get("query_context", {}),
            "candidate_docs": [
                {"id": doc["id"], "title": doc["title"], "text": doc["text"],
                 "sentence_table": tables[doc["id"]]}
                for doc in docs
            ],
            "claims": claims,
            "active_claim_ids": [claim["id"] for claim in claims if claim["id"] not in excluded_ids],
            "upstream_excluded_claim_ids": excluded_ids,
            "answer_cluster_id_by_claim": clusters,
        })
    out.mkdir(parents=True, exist_ok=False)
    for name, chunk in (("blind_a.jsonl", rows[:25]), ("blind_b.jsonl", rows[25:])):
        with (out / name).open("w", encoding="utf-8", newline="\n") as handle:
            for row in chunk:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "stage": "blind_prepare",
        "source_ids": str(IDS_PATH.relative_to(ROOT)),
        "source_trace": str(TRACE_PATH.relative_to(ROOT)),
        "count": len(rows),
        "files": {"blind_a": {"path": str((out / "blind_a.jsonl").resolve()), "count": 25},
                  "blind_b": {"path": str((out / "blind_b.jsonl").resolve()), "count": 25}},
        "fields": ["id", "query", "dataset", "subset", "split", "query_context",
                   "candidate_docs", "claims", "active_claim_ids",
                   "upstream_excluded_claim_ids", "answer_cluster_id_by_claim"],
        "candidate_doc_fields": ["id", "title", "text", "sentence_table"],
        "claim_fields": ["id", "source_id", "condition", "answer", "statement",
                         "sentence_ids", "support_span", "sentence_table"],
        "tree_constraints": {"max_depth": 1, "max_branches": 4},
    }
    (out / "blind_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out.resolve()), "rows": len(rows),
                      "claims": sum(len(r["claims"]) for r in rows),
                      "active": sum(len(r["active_claim_ids"]) for r in rows)}, ensure_ascii=False))


def _source_rows() -> tuple[dict[str, dict], dict[str, dict]]:
    return load_jsonl(TRACE_PATH), load_jsonl(TRAIN_PATH)


def render_downstream(example, documents, claims, tree, attributions, unresolved_noise,
                      top_k=5, encode_conditions=None):
    """One unchanged route/select/prompt path for replay and later Oracle trees."""
    from cam_rag.method.generation import route, select_evidence, tree_prompt
    from cam_rag.method.splitting import residual_nodes
    if encode_conditions is None:
        def encode_conditions(_texts):
            raise RuntimeError("explicit query context requires a real condition encoder")
    nodes, routing = route(tree, example, encode_conditions)
    if len(nodes) == 1 and not nodes[0]["conditions"]:
        selected, branches, residual_claims, conflicts = documents[:top_k], tree.get("branches", []), [], []
        # Source traces store the exact dense fallback branch; Oracle no_split builds it upstream.
        if not branches:
            branches = [{"node_id": "root", "conditions": [],
                         "evidence_ids": [d["id"] for d in selected]}]
    else:
        selection_trace = {}
        selected, branches = select_evidence(nodes, claims, documents, top_k,
                                             residual_nodes(tree), selection_trace)
        residual_claims = selection_trace.get("residual_claims", [])
        aliases = {d["id"]: f"Fragment {i + 1}" for i, d in enumerate(selected)}
        conflicts = [{"cluster_pair": item["cluster_pair"],
                      "answers": [claims[p]["answer"] for p in item["pair"]],
                      "passages": [aliases[claims[p]["source_id"]] for p in item["pair"]]}
                     for item in attributions
                     if item.get("cluster_pair") in unresolved_noise
                     and all(claims[p]["source_id"] in aliases for p in item["pair"])]
    prompt = tree_prompt(example, selected, branches, conflicts, residual_claims)
    return {"selected": selected, "branches": branches, "prompt": prompt, "routing": routing}


def validate_source_downstream() -> None:
    """Replay only the existing tree through the unchanged downstream functions."""
    traces, examples = _source_rows()
    passed = 0
    failures = []
    for qid, row in traces.items():
        trace = row["cam_trace"]
        example = examples[qid]
        docs_by_id = {d["id"]: dict(d) for d in example["evidence"]}
        claim_by_source = {}
        for claim in trace["claims"]:
            claim_by_source.setdefault(claim["source_id"], claim)
        for doc in docs_by_id.values():
            doc["retrieval_score"] = claim_by_source.get(doc["id"], {}).get("retrieval_score")
        documents = [docs_by_id[d] for d in trace["candidate_ids"]]
        rendered = render_downstream(example, documents, trace["claims"], trace["tree"],
                                     trace.get("attributions", []), trace.get("unresolved_noise", []))
        prompt = rendered["prompt"]
        expected_call = next(c for c in trace["calls"] if c["stage"] == "tree_generation")
        actual_ids = [d["id"] for d in rendered["selected"]]
        expected_ids = row["evidence_ids"]
        if prompt != expected_call["prompt"] or actual_ids != expected_ids:
            failures.append({"id": qid, "prompt_equal": prompt == expected_call["prompt"],
                             "evidence_equal": actual_ids == expected_ids,
                             "actual": actual_ids, "expected": expected_ids})
        else:
            passed += 1
    result = {"checked": len(traces), "passed": passed, "failed": len(failures),
              "failures": failures}
    print(json.dumps(result, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


def _read_plans(paths: list[pathlib.Path]) -> list[dict]:
    plans = []
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if text.startswith("["):
            plans.extend(json.loads(text))
        else:
            plans.extend(json.loads(line) for line in text.splitlines() if line.strip())
    return plans


def normalize_plans(plan_paths: list[pathlib.Path], output: pathlib.Path) -> None:
    """Only fill missing uncertain bookkeeping; never alter resolved assignments."""
    traces, _ = _source_rows()
    plans = _read_plans(plan_paths)
    seen = set()
    normalized = []
    for plan in plans:
        qid = plan["id"]
        if qid in seen or qid not in traces:
            raise ValueError(f"duplicate or unknown plan id: {qid}")
        seen.add(qid)
        row = dict(plan)
        if row.get("status") == "uncertain" and "unclassified_claim_ids" not in row:
            trace = traces[qid]["cam_trace"]
            upstream = {x["claim_id"] for x in trace.get("excluded", [])}
            active = {c["id"] for c in trace["claims"]} - upstream
            assigned = {cid for b in row.get("branches", []) for cid in b.get("claim_ids", [])}
            assigned.update(row.get("residual_claim_ids", []))
            assigned.update(x["claim_id"] for x in row.get("excluded_claims", []))
            row["unclassified_claim_ids"] = sorted(active - assigned)
        normalized.append(row)
    if len(normalized) != 50:
        raise ValueError("normalization requires both consensus halves totaling 50 plans")
    output.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in normalized), encoding="utf-8")
    print(json.dumps({"normalized": len(normalized), "output": str(output.resolve()),
                      "filled_uncertain": sum(p.get("status") == "uncertain" and "unclassified_claim_ids" in p for p in normalized)}, ensure_ascii=False))


def compile_plans(plan_paths: list[pathlib.Path], output: pathlib.Path | None, require_full: bool = True) -> None:
    """Validate blind plans and materialize frozen trees; never infers semantics."""
    from cam_rag.method.claims import valid_claim
    traces, examples = _source_rows()
    plans = _read_plans(plan_paths)
    if len({p.get("id") for p in plans}) != len(plans) or not {p.get("id") for p in plans}.issubset(set(traces)):
        raise ValueError("plans contain duplicate or unknown source IDs")
    if require_full and (len(plans) != 50 or {p.get("id") for p in plans} != set(traces)):
        raise ValueError("plans must contain exactly the fixed 50 source IDs")
    frozen = []
    for plan in plans:
        qid = plan["id"]
        trace = traces[qid]["cam_trace"]
        claims = trace["claims"]
        by_id = {c["id"]: (i, c) for i, c in enumerate(claims)}
        upstream = {x["claim_id"] for x in trace.get("excluded", [])}
        active = {c["id"] for c in claims} - upstream
        status = plan.get("status")
        if status not in {"split", "no_split", "uncertain"}:
            raise ValueError(f"{qid}: invalid status")
        if status == "uncertain":
            frozen.append({"id": qid, "status": status, "uncertainty_reason_code": plan.get("uncertainty_reason_code"),
                           "reason": plan.get("reason", ""), "unclassified_claim_ids": plan.get("unclassified_claim_ids", []),
                           "tree": None, "oracle_excluded_claim_ids": []})
            continue
        branches = plan.get("branches", [])
        excluded = [x["claim_id"] for x in plan.get("excluded_claims", [])]
        residual = set(plan.get("residual_claim_ids", []))
        branch_ids = [cid for b in branches for cid in b.get("claim_ids", [])]
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError(f"{qid}: duplicate Claim IDs across branches")
        partition = set(branch_ids) | residual | set(excluded)
        if set(branch_ids) & residual or set(branch_ids) & set(excluded) or residual & set(excluded):
            raise ValueError(f"{qid}: branch/residual/excluded overlap")
        if partition != active:
            raise ValueError(f"{qid}: resolved claims do not partition active claims")
        if status == "split" and not 2 <= len(branches) <= 4:
            raise ValueError(f"{qid}: split must have 2-4 branches")
        if status == "no_split" and branches:
            raise ValueError(f"{qid}: no_split cannot carry branches")
        clusters = {c: y for c, y in ((cid, y) for y, group in enumerate(trace.get("answer_clusters", [])) for cid in group.get("claim_ids", []))}
        weights = trace.get("reliability", {})
        for branch in branches:
            anchor = branch.get("anchor_claim_id")
            if anchor not in branch.get("claim_ids", []) or anchor not in active:
                raise ValueError(f"{qid}: invalid branch anchor")
            if len({clusters.get(cid) for cid in [anchor]}) != 1:
                raise ValueError(f"{qid}: anchor lacks source answer cluster")
            support_map = branch.get("support_sentence_ids", {})
            for cid in branch["claim_ids"]:
                if cid not in active or cid not in by_id:
                    raise ValueError(f"{qid}: invalid branch Claim {cid}")
                c = by_id[cid][1]
                sids = support_map.get(cid, [])
                if not sids or len(sids) > 2 or any(s not in c["sentence_table"] for s in sids):
                    raise ValueError(f"{qid}: invalid support sentence for {cid}")
                if not valid_claim(c):
                    raise ValueError(f"{qid}: branch Claim is not source-valid {cid}")
        if status == "split" and len({clusters.get(b["anchor_claim_id"]) for b in branches}) != len(branches):
            raise ValueError(f"{qid}: split anchors must use distinct original clusters")
        root_indices = [by_id[cid][0] for cid in active - set(excluded)]
        root_indices.sort()
        tree = {"id": "root", "indices": root_indices, "conditions": [],
                "claim_ids": [claims[i]["id"] for i in root_indices],
                "claim_weights": {claims[i]["id"]: float(weights[claims[i]["id"]]) for i in root_indices},
                "evidence_ids": list(dict.fromkeys(claims[i]["source_id"] for i in root_indices)),
                "weight": sum(float(weights[claims[i]["id"]]) for i in root_indices),
                "data_bits": 0.0, "condition_scopes": [], "path_support": {claims[i]["id"]: [] for i in root_indices},
                "anchor_index": None, "residual_indices": [by_id[cid][0] for cid in residual],
                "residual_weight": sum(float(weights[cid]) for cid in residual), "children": [],
                "candidate_splits": [], "stop_reason": "oracle_no_split" if status == "no_split" else "oracle_split"}
        for n, branch in enumerate(branches):
            ids = branch["claim_ids"]
            support_map = branch.get("support_sentence_ids", {})
            path_support = {cid: [{"condition": branch["condition"], "sentence_ids": support_map.get(cid, []),
                                   "source_id": by_id[cid][1]["source_id"], "claim_id": cid}
                            ] for cid in ids}
            child_indices = sorted(by_id[cid][0] for cid in ids)
            tree["children"].append({"id": f"root.{n}", "indices": child_indices,
                "conditions": [branch["condition"]], "claim_ids": ids,
                "claim_weights": {cid: float(weights[cid]) for cid in ids},
                "evidence_ids": list(dict.fromkeys(by_id[cid][1]["source_id"] for cid in ids)),
                "weight": sum(float(weights[cid]) for cid in ids), "data_bits": 0.0,
                "condition_scopes": [{"condition": branch["condition"]}], "path_support": path_support,
                "anchor_index": by_id[branch["anchor_claim_id"]][0], "residual_indices": [],
                "residual_weight": 0.0, "children": [], "candidate_splits": [], "stop_reason": "oracle_leaf"})
        frozen.append({"id": qid, "status": status, "reason": plan.get("reason", ""), "tree": tree,
                       "oracle_excluded_claim_ids": excluded, "upstream_excluded_claim_ids": sorted(upstream),
                       "candidate_ids": trace["candidate_ids"], "plan": plan})
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            for row in frozen:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        metadata = {"stage": "oracle_freeze", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source_inputs": [str(p.resolve()) for p in plan_paths],
                    "output": str(output.resolve()), "total": len(frozen),
                    "resolved": sum(r["status"] != "uncertain" for r in frozen),
                    "split": sum(r["status"] == "split" for r in frozen),
                    "no_split": sum(r["status"] == "no_split" for r in frozen),
                    "uncertain": sum(r["status"] == "uncertain" for r in frozen),
                    "upstream_claims_and_weights_reused": True,
                    "upstream_reuse_new_generation_cost": False,
                    "oracle_annotation_cost": "unknown",
                    "max_depth": 1, "max_branches": 4, "top_k": 5}
        (output.parent / "oracle_freeze_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"compiled": len(frozen), "output": str(output.resolve()) if output else None,
                      "uncertain": sum(r["status"] == "uncertain" for r in frozen)}, ensure_ascii=False))


def generate_frozen(frozen_path: pathlib.Path, output: pathlib.Path, execute: bool = False) -> None:
    """Generate once per resolved frozen tree; dry-run is the default safety gate."""
    frozen = [json.loads(line) for line in frozen_path.open(encoding="utf-8") if line.strip()]
    traces, examples = _source_rows()
    source_run = json.loads((ROOT / "results" / "condambigqa_split_first50_evidence_condition_qwen3_8b_20261207" / "run.json").read_text(encoding="utf-8"))
    metadata = {"stage": "oracle_generate", "frozen": str(frozen_path.resolve()), "count": len(frozen),
                "execute": execute, "model": source_run.get("model"), "base_url": source_run.get("base_url"),
                "disable_thinking": source_run.get("disable_thinking"), "top_k": source_run.get("top_k", 5),
                "generation_max_tokens": source_run.get("cam_settings", {}).get("generation_max_tokens", 2048),
                "connection_retries": 0, "no_canary": True}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not execute:
        print(json.dumps({"dry_run": True, "metadata": str((output / "run.json").resolve()),
                          "resolved": sum(r["status"] != "uncertain" for r in frozen)}, ensure_ascii=False))
        return
    from cam_rag.client import ChatClient
    from cam_rag.structured import parse_structured
    api_key = os.environ.get("CAM_RAG_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("set CAM_RAG_API_KEY or OPENAI_API_KEY before generation")
    client = ChatClient(source_run["base_url"], source_run["model"], api_key=api_key,
                        connection_retries=0, disable_thinking=source_run.get("disable_thinking", False))
    responses = output / "responses.jsonl"
    predictions = output / "predictions.jsonl"
    with responses.open("a", encoding="utf-8", newline="\n") as response_file, predictions.open("a", encoding="utf-8", newline="\n") as prediction_file:
        for item in frozen:
            qid = item["id"]
            if item["status"] == "uncertain":
                prediction_file.write(json.dumps({"id": qid, "status": "uncertain", "reason": item.get("reason", "")}, ensure_ascii=False) + "\n")
                prediction_file.flush()
                continue
            trace = traces[qid]["cam_trace"]
            example = examples[qid]
            docs_by_id = {d["id"]: dict(d) for d in example["evidence"]}
            claim_by_source = {c["source_id"]: c for c in trace["claims"]}
            for doc in docs_by_id.values():
                doc["retrieval_score"] = claim_by_source.get(doc["id"], {}).get("retrieval_score")
            documents = [docs_by_id[d] for d in trace["candidate_ids"]]
            rendered = render_downstream(example, documents, trace["claims"], item["tree"],
                                         trace.get("attributions", []), trace.get("unresolved_noise", []),
                                         source_run.get("top_k", 5))
            aliases = {} if len(rendered["branches"]) == 1 and not rendered["branches"][0].get("conditions") else {
                label: f"Fragment {i + 1}" for i in range(len(rendered["selected"])) for label in (f"P{i + 1}", f"[P{i + 1}]")}
            parser_method = ("condition_first" if not aliases else
                             "flat" if example["dataset"] in ("conditionalqa", "faitheval") else "cam_rag")
            try:
                response = client.generate(rendered["prompt"], metadata["generation_max_tokens"])
            except Exception as error:
                failure = {"id": qid, "status": "generation_error", "prompt": rendered["prompt"],
                           "error": repr(error), "usage": None, "usage_unknown": True}
                response_file.write(json.dumps(failure, ensure_ascii=False) + "\n"); response_file.flush()
                raise
            record = {"id": qid, "status": "response_received", "prompt": rendered["prompt"],
                      "evidence_ids": [d["id"] for d in rendered["selected"]], "response": response}
            response_file.write(json.dumps(record, ensure_ascii=False) + "\n"); response_file.flush()
            prediction, _ = parse_structured(response["text"], rendered["selected"], example["dataset"],
                                             parser_method, response["finish_reason"], aliases)
            prediction_file.write(json.dumps({"id": qid, "status": "complete", "prediction": prediction,
                                              "usage": response["usage"], "attempts": response["attempts"]}, ensure_ascii=False) + "\n")
            prediction_file.flush()


def evaluate_frozen(frozen_path: pathlib.Path, generation_dir: pathlib.Path, output: pathlib.Path,
                    execute: bool = False) -> None:
    """Score only an already frozen tree; dry-run does not read references."""
    frozen = [json.loads(line) for line in frozen_path.open(encoding="utf-8") if line.strip()]
    statuses = {r["id"]: r["status"] for r in frozen}
    metadata = {"stage": "oracle_evaluate", "frozen": str(frozen_path.resolve()),
                "generation_dir": str(generation_dir.resolve()), "execute": execute,
                "uncertain": sorted(qid for qid, status in statuses.items() if status == "uncertain"),
                "baselines": {"current_cam": "results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/predictions.jsonl",
                              "20099db": "results/condambigqa_split_first50_cam_v22_partial_rollback_qwen3_8b_20261207_retry2/predictions.jsonl",
                              "condition_first": "results/condambigqa_full_excl_dev50_qwen3_8b_20261204/baselines/predictions.jsonl"}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not execute:
        print(json.dumps({"dry_run": True, "metadata": str((output / "run.json").resolve()),
                          "resolved": sum(s != "uncertain" for s in statuses.values())}, ensure_ascii=False))
        return
    from cam_rag.evaluate import score
    examples = load_jsonl(TRAIN_PATH)
    generated = load_jsonl(generation_dir / "predictions.jsonl")
    baseline_paths = [ROOT / p for p in (metadata["baselines"]["current_cam"], metadata["baselines"]["20099db"], metadata["baselines"]["condition_first"])]
    baseline_rows = []
    for path in baseline_paths:
        if path.name == "predictions.jsonl" and "baselines" in str(path):
            with path.open(encoding="utf-8") as handle:
                rows = {row["id"]: row for row in map(json.loads, handle)
                        if row.get("method") == "condition_first"}
        else:
            rows = load_jsonl(path)
        baseline_rows.append(rows)
    records = []
    for qid, status in statuses.items():
        if status == "uncertain":
            records.append({"id": qid, "status": status, "reason": next(x.get("reason", "") for x in frozen if x["id"] == qid), "metrics": None})
            continue
        metrics = {"oracle": score(examples[qid], generated[qid]["prediction"])}
        for label, rows in zip(("current_cam", "20099db", "condition_first"), baseline_rows):
            if qid not in rows:
                raise ValueError(f"baseline missing fixed qid {qid}: {label}")
            metrics[label] = score(examples[qid], rows[qid]["prediction"])
        records.append({"id": qid, "status": status, "metrics": metrics})
    with (output / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    methods = ("oracle", "current_cam", "20099db", "condition_first")
    metric_names = ("proxy_answer_f1", "proxy_condition_f1", "proxy_joint_f1", "proxy_citation_precision")
    groups = {"overall": [r for r in records if r["metrics"] is not None],
              "split": [r for r in records if r["status"] == "split"],
              "no_split": [r for r in records if r["status"] == "no_split"]}
    responses_path = generation_dir / "responses.jsonl"
    response_rows = [json.loads(line) for line in responses_path.open(encoding="utf-8") if line.strip()]
    successful_responses = [r for r in response_rows if r.get("status") == "response_received"]
    cost = {"new_final_generation_successes": len(successful_responses),
            "new_final_generation_failures": sum(r.get("status") == "generation_error" for r in response_rows),
            "prompt_tokens": sum(r["response"]["usage"].get("prompt_tokens", 0) for r in successful_responses),
            "completion_tokens": sum(r["response"]["usage"].get("completion_tokens", 0) for r in successful_responses),
            "total_tokens": sum(r["response"]["usage"].get("total_tokens", 0) for r in successful_responses),
            "truncation_attempts": sum(len(r["response"].get("attempts", [])) for r in successful_responses),
            "failed_usage": "unknown", "upstream_reuse_new_cost": 0, "oracle_annotation_cost": "unknown"}
    summary = {"counts": {k: len(v) for k, v in groups.items()}, "uncertain": [r for r in records if r["status"] == "uncertain"], "metrics": {}, "paired": {}, "cost": cost}
    for group, rows in groups.items():
        summary["metrics"][group] = {m: {metric: sum(r["metrics"][m][metric] for r in rows) / len(rows)
                                          for metric in metric_names} for m in methods}
        summary["paired"][group] = {}
        for baseline in methods[1:]:
            diffs = {metric: [r["metrics"]["oracle"][metric] - r["metrics"][baseline][metric] for r in rows]
                     for metric in metric_names}
            summary["paired"][group][baseline] = {metric: {"delta_mean": sum(vals) / len(vals),
                "oracle_wins": sum(v > 1e-12 for v in vals), "baseline_wins": sum(v < -1e-12 for v in vals),
                "ties": sum(abs(v) <= 1e-12 for v in vals)} for metric, vals in diffs.items()}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["group", "method", *metric_names])
        for group in ("overall", "split", "no_split"):
            for method in methods:
                writer.writerow([group, method, *[summary["metrics"][group][method][metric] for metric in metric_names]])
    report = ["Oracle Condition Tree diagnostic report", "", f"Scored resolved: {len(groups['overall'])}/30; uncertain: {len(summary['uncertain'])}/50", ""]
    for group in ("overall", "split", "no_split"):
        report.append(f"[{group} n={len(groups[group])}]")
        for method in methods:
            vals = summary["metrics"][group][method]
            report.append(method + ": " + ", ".join(f"{k}={v:.6f}" for k, v in vals.items()))
        report.append("")
    report.append("Uncertain IDs and reasons:")
    for row in summary["uncertain"]:
        report.append(f"{row['id']}\t{row.get('reason', '')}")
    (output / "final_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"scored": len(groups["overall"]), "uncertain": len(summary["uncertain"]),
                      "output": str(output.resolve())}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=pathlib.Path)
    sub.add_parser("validate")
    comp = sub.add_parser("compile")
    comp.add_argument("plans", nargs="+", type=pathlib.Path)
    comp.add_argument("--output", type=pathlib.Path, required=True)
    norm = sub.add_parser("normalize")
    norm.add_argument("plans", nargs="+", type=pathlib.Path)
    norm.add_argument("--output", type=pathlib.Path, required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--frozen", type=pathlib.Path, required=True)
    gen.add_argument("--output", type=pathlib.Path, required=True)
    gen.add_argument("--execute", action="store_true", help="actually POST; omitted means metadata-only dry run")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--frozen", type=pathlib.Path, required=True)
    ev.add_argument("--generation-dir", type=pathlib.Path, required=True)
    ev.add_argument("--output", type=pathlib.Path, required=True)
    ev.add_argument("--execute", action="store_true", help="read references and score; omitted means metadata-only dry run")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare((args.output or choose_output()).resolve())
    elif args.stage == "validate":
        validate_source_downstream()
    elif args.stage == "compile":
        compile_plans(args.plans, args.output.resolve())
    elif args.stage == "normalize":
        normalize_plans(args.plans, args.output.resolve())
    elif args.stage == "generate":
        generate_frozen(args.frozen.resolve(), args.output.resolve(), args.execute)
    elif args.stage == "evaluate":
        evaluate_frozen(args.frozen.resolve(), args.generation_dir.resolve(), args.output.resolve(), args.execute)


if __name__ == "__main__":
    main()
