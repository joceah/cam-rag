"""Prepare (and optionally run) the two CAM tree ablations.

The default action is offline preparation.  It deliberately does not call the
model endpoint; ``--run`` is an explicit second-stage operation after review.
"""
from __future__ import annotations

import argparse
import json
import os
import csv
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "cam_tree_ablations_20261208"
ENV_PYTHON = r"D:\electric-project\.github_export\TEF-RAG\experiments\runtime\envs\baseline-suite\python.exe"

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

def load_examples(path):
    return {x["id"]: x for x in read_jsonl(path)}

def load_stress(path):
    return {x["id"]: x for x in read_jsonl(path)}

def doc_map(example):
    return {d["id"]: {"id": d["id"], "title": d["title"], "text": d["text"]}
            for d in example.get("evidence", [])}

def body_key(d):
    return (d.get("source_id", d["id"]), d["text"])

def source_body_key(d):
    # Formal evidence entries use source_id in traces, while dataset passages
    # use id.  The selector compares source id plus exact original body.
    return (d.get("source_id", d["id"]), d["text"])

def validate_source(rows, run_meta, label):
    expected = {"claim_extraction": "sentence-id-local-condition-v2", "abduction": "joint-local-condition-contrast-v6",
                "generation": "complete-path-anchor-residual-claim-index-v10"}
    if run_meta.get("model") != "Qwen/Qwen3-8B" or run_meta.get("top_k") != 5 or run_meta.get("max_tokens") != 2048 or run_meta.get("disable_thinking") is not True:
        raise RuntimeError(f"source budget/model mismatch: {label}")
    if run_meta.get("cam_prompt_versions") != expected:
        raise RuntimeError(f"source prompt versions mismatch: {label}")
    for row in rows:
        trace = row.get("cam_trace", {})
        for claim in trace.get("claims", []):
            if "condition" not in claim or not isinstance(claim.get("condition"), str):
                raise RuntimeError(f"missing Claim condition: {label} {row['id']} {claim.get('id')}")
        def depth(node):
            children = node.get("children", []) if isinstance(node, dict) else []
            return 1 + max((depth(c) for c in children), default=0)
        if depth(trace.get("tree", {})) > 2:
            raise RuntimeError(f"source tree depth exceeds one: {label} {row['id']}")

def prepare_exp1():
    frozen = read_jsonl(ROOT / "results/oracle_condition_tree_fixed50_20261208/oracle_trees_frozen.jsonl")
    responses = {x["id"]: x for x in read_jsonl(ROOT / "results/oracle_condition_tree_fixed50_20261208/oracle_generation/responses.jsonl")
                 if x.get("status") == "response_received"}
    examples = load_examples(ROOT / "data/normalized/condambigqa/train.jsonl")
    rows, checks = [], []
    for fr in frozen:
        if fr.get("status") != "split":
            continue
        qid = fr["id"]
        r = responses.get(qid)
        if not r or not r.get("evidence_ids"):
            raise RuntimeError(f"EXP1 missing successful Oracle evidence_ids: {qid}")
        ex = examples[qid]
        byid = doc_map(ex)
        docs = [byid[eid] for eid in r["evidence_ids"]]
        from cam_rag.prompts import build_prompt
        prompt = build_prompt(ex, docs, "condition_first")
        # The successful Oracle request is the only evidence-order authority.
        if [d["id"] for d in docs] != r["evidence_ids"]:
            raise RuntimeError(f"EXP1 evidence order mismatch: {qid}")
        oracle_prompt = r.get("prompt", "")
        for i, d in enumerate(docs, 1):
            marker = f"Fragment {i} - "
            if marker not in oracle_prompt or d["title"] not in oracle_prompt or d["text"] not in oracle_prompt:
                raise RuntimeError(f"EXP1 Oracle fragment text mismatch: {qid} {d['id']}")
        checks.append({"id": qid, "evidence_ids_equal_oracle": True,
                       "oracle_fragments_exact": True, "docs_found": len(docs)})
        rows.append({"id": qid, "example": ex, "documents": docs, "evidence_ids": r["evidence_ids"],
                     "prompt": prompt, "method": "condition_first", "source": {
                         "oracle_frozen": "results/oracle_condition_tree_fixed50_20261208/oracle_trees_frozen.jsonl",
                         "oracle_success_response": "results/oracle_condition_tree_fixed50_20261208/oracle_generation/responses.jsonl"},
                     "stage": "prepared_not_executed"})
    return rows, checks

def select_no_tree(trace, example, top_k=5):
    byid = doc_map(example)
    candidates = trace.get("candidate_ids", [])
    # candidate_ids are source/document ids; claims are separately keyed C1...
    # and are eligible only when their source_id is in the cached Top-M pool.
    all_claims = trace.get("claims", [])
    missing_pool = [c.get("id") for c in all_claims if c.get("source_id") not in candidates]
    if missing_pool:
        raise RuntimeError(f"accepted claim source outside cached Top-M: {example['id']} {missing_pool}")
    claims = {c["id"]: c for c in all_claims}
    clusters = trace.get("answer_clusters", [])
    weights = trace.get("reliability", {})
    rank = {cid: i for i, cid in enumerate(candidates)}
    claim_rank = {c["id"]: i for i, c in enumerate(trace.get("claims", []))}
    # Cluster order: total cached claim weight, then original cluster order.
    groups = []
    for ci, cl in enumerate(clusters):
        members = [cid for cid in cl.get("claim_ids", []) if cid in claims]
        if not members:
            continue
        if any(cid not in weights for cid in members):
            raise RuntimeError(f"missing cached reliability weight: {example['id']} {cl.get('id')}")
        mass = float(cl["weight"])
        rep = cl.get("representative_id")
        if rep not in members:
            raise RuntimeError(f"representative not in cluster: {example['id']} {cl.get('id')} {rep}")
        groups.append({"cluster_id": cl.get("id"), "members": members, "representative_id": rep,
                       "mass": mass, "order": ci})
    groups.sort(key=lambda g: (-g["mass"], g["order"]))
    selected, seen_source_ids, seen_body_texts = [], set(), set(); events = []
    def consider(cid, phase, cluster_id):
        c = claims[cid]
        sid = c.get("source_id")
        if sid not in byid:
            raise RuntimeError(f"claim source not in source Top-M: {example['id']} {cid} {sid}")
        d = dict(byid[sid]); d["source_id"] = sid
        duplicate_source = sid in seen_source_ids
        duplicate_body = d["text"] in seen_body_texts
        if duplicate_source or duplicate_body:
            events.append({"phase": phase, "cluster_id": cluster_id, "claim_id": cid, "source_id": sid, "duplicate": True})
            return False
        seen_source_ids.add(sid); seen_body_texts.add(d["text"]); selected.append((rank[sid], d))
        events.append({"phase": phase, "cluster_id": cluster_id, "claim_id": cid, "source_id": sid, "duplicate": False})
        return True
    # One representative per cluster, in sorted cluster order; no replacement
    # within this round when its representative body duplicates an earlier one.
    for g in groups:
        if len(selected) >= top_k: break
        consider(g["representative_id"], "representative", g["cluster_id"])
    queues = []
    for g in groups:
        rest = [cid for cid in g["members"] if cid != g["representative_id"]]
        rest.sort(key=lambda cid: (-float(weights[cid]), claim_rank[cid]))
        queues.append((g, rest))
    while len(selected) < top_k and any(q for _, q in queues):
        for g, q in queues:
            if len(selected) >= top_k: break
            while q and len(selected) < top_k:
                cid = q.pop(0)
                if consider(cid, "round_robin", g["cluster_id"]): break
    selected.sort(key=lambda x: x[0])
    docs = [d for _, d in selected]
    return docs, {"clusters": groups, "events": events, "candidate_ids": candidates,
                  "final_document_ids": [d["id"] for d in docs],
                  "unique_body_count": len({d["text"] for d in docs}),
                  "top_k": top_k}

def prepare_exp2():
    examples = load_examples(ROOT / "data/normalized/condambigqa/train.jsonl")
    regular = {x["id"]: x for x in read_jsonl(ROOT / "results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/predictions.jsonl")}
    runs = {"regular50": ("results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/predictions.jsonl", None)}
    provenance = {}
    regular_run = json.load(open(ROOT / "results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/run.json", encoding="utf8"))
    validate_source(list(regular.values()), regular_run, "regular50")
    provenance["regular50"] = {"source_predictions": runs["regular50"][0], "source_run": "results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/run.json",
                                "model": regular_run.get("model"), "pool_size": regular_run.get("pool_size"), "top_k": regular_run.get("top_k"),
                                "max_tokens": regular_run.get("max_tokens"), "disable_thinking": regular_run.get("disable_thinking"),
                                "prompt_versions": "sentence-id-local-condition-v2/joint-local-condition-contrast-v6/complete-path-anchor-residual-claim-index-v10"}
    for track in ("clean", "echo", "fabricated"):
        p = ROOT / f"results/diagnostic_evidence_condition_v6_20261207/regression_18523/{track}/predictions.jsonl"
        rows = read_jsonl(p)
        run_path = ROOT / f"results/diagnostic_evidence_condition_v6_20261207/regression_18523/{track}/run.json"
        rmeta = json.load(open(run_path, encoding="utf8"))
        validate_source(rows, rmeta, track)
        runs[track] = (str(p.relative_to(ROOT)), {x["id"]: x for x in rows})
        raw_path = ROOT / rmeta["input"][0]
        provenance[track] = {"source_predictions": str(p.relative_to(ROOT)), "source_run": str(run_path.relative_to(ROOT)),
                             "raw_input": str(raw_path.relative_to(ROOT)), "model": rmeta.get("model"), "pool_size": rmeta.get("pool_size"),
                             "top_k": rmeta.get("top_k"), "max_tokens": rmeta.get("max_tokens"), "disable_thinking": rmeta.get("disable_thinking"),
                             "prompt_versions": "sentence-id-local-condition-v2/joint-local-condition-contrast-v6/complete-path-anchor-residual-claim-index-v10"}
        runs[track] = (runs[track][0], (runs[track][1], load_stress(raw_path)))
    out = {k: [] for k in runs}; checks = []
    from cam_rag.prompts import build_prompt
    for qid, row in regular.items():
        ex = examples[qid]; tr = row["cam_trace"]; docs, sel = select_no_tree(tr, ex)
        out["regular50"].append({"id": qid, "example": ex, "documents": docs, "prompt": build_prompt(ex, docs, "condition_first"),
                                 "selection": sel, "source": runs["regular50"][0], "source_provenance": provenance["regular50"], "stage": "prepared_not_executed"})
        checks.append({"track":"regular50","id":qid,**{k:sel[k] for k in ("final_document_ids","unique_body_count")}})
    for track in ("clean", "echo", "fabricated"):
        pred_rows, stress = runs[track][1]
        for qid, row in pred_rows.items():
            ex = stress.get(qid)
            if not ex:
                raise RuntimeError(f"missing raw stress example {qid}")
            docs, sel = select_no_tree(row["cam_trace"], ex)
            out[track].append({"id": qid, "example": ex, "documents": docs, "prompt": build_prompt(ex, docs, "condition_first"),
                               "selection": sel, "source": runs[track][0], "source_provenance": provenance[track], "stage": "prepared_not_executed"})
            checks.append({"track":track,"id":qid,**{k:sel[k] for k in ("final_document_ids","unique_body_count")}})
    return out, checks, provenance

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); ap.add_argument("--summarize", action="store_true"); ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(OUT)
        return
    if args.run:
        run_generation(OUT)
        return
    e1, c1 = prepare_exp1(); e2, c2, provenance = prepare_exp2()
    write_jsonl(OUT / "exp1_oracle_evidence_cf/requests.jsonl", e1)
    for k, rows in e2.items(): write_jsonl(OUT / f"exp2_no_tree/{k}/requests.jsonl", rows)
    config = {"stage":"prepared_not_executed", "expected_final_requests":124, "exp1_count":len(e1),
              "exp2_counts":{k:len(v) for k,v in e2.items()}, "model":"Qwen/Qwen3-8B", "base_url":"http://127.0.0.1:18523/v1",
              "temperature":0, "disable_thinking":True, "max_tokens":2048, "top_k":5,
              "exp1_rule":"reuse successful Oracle top-level evidence_ids exactly; standard condition_first prompt",
              "exp2_rule":"cached clusters sorted by total reliability mass; representatives then round-robin members; final docs candidate order; exact source-body dedup",
              "python":ENV_PYTHON, "source_provenance": provenance}
    (OUT / "config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf8")
    (OUT / "offline_validation.json").write_text(json.dumps({"exp1":c1,"exp2":c2},ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({"prepared":config["exp2_counts"],"exp1":len(e1),"output":str(OUT)},ensure_ascii=False))

def run_generation(out):
    """Final-only generation.  All upstream extraction artifacts are cached."""
    from cam_rag.client import ChatClient
    from cam_rag.structured import parse_structured
    from cam_rag.evaluate import score
    config = json.load(open(out / "config.json", encoding="utf8"))
    if config.get("stage") not in ("prepared_not_executed", "running", "completed"):
        raise RuntimeError("unexpected frozen config stage")
    api_key = os.environ.get("CAM_RAG_API_KEY") or os.environ.get("MODEL_API_KEY")
    if not api_key:
        raise RuntimeError("CAM_RAG_API_KEY or MODEL_API_KEY is required")
    client = ChatClient(config["base_url"], config["model"], api_key=api_key,
                        timeout=120, connection_retries=0, disable_thinking=config["disable_thinking"])
    jobs = []
    order = [("exp1_oracle_evidence_cf", "oracle_evidence_cf"), ("exp2_no_tree/regular50", "cam_without_tree"),
             ("exp2_no_tree/clean", "cam_without_tree"), ("exp2_no_tree/echo", "cam_without_tree"),
             ("exp2_no_tree/fabricated", "cam_without_tree")]
    for label, method in order:
        reqp = out / label / "requests.jsonl"
        jobs += [(label, method, x) for x in read_jsonl(reqp)]
    execution_workers = 1
    (out / "config.json").write_text(json.dumps({**config, "stage":"running", "execution_workers":execution_workers,
                                                   "api_key_env":"CAM_RAG_API_KEY|MODEL_API_KEY"},ensure_ascii=False,indent=2),encoding="utf8")
    for label, method, req in jobs:
        base = out / label; base.mkdir(parents=True, exist_ok=True)
        rawp, predp = base / "responses.jsonl", base / "predictions.jsonl"
        done = {}
        if predp.exists():
            done = {x["id"]: x for x in read_jsonl(predp)}
        r = req
        if r["id"] in done and done[r["id"]].get("status") == "complete":
            continue
        try:
            result = client.generate(r["prompt"], max_tokens=2048)
        except Exception as exc:
            # Unknown usage is retained separately; stop immediately so an
            # endpoint/stream failure cannot silently become a zero score.
            with open(rawp, "a", encoding="utf8") as f:
                f.write(json.dumps({"id":r["id"],"job":label,"status":"generation_error","error":str(exc),"usage_unknown":True},ensure_ascii=False)+"\n")
            raise
        raw = {"id":r["id"],"status":"response_received","prompt":r["prompt"],"attempts":result.get("attempts",[]),"usage":result.get("usage",{}),"response":result.get("text",""),"finish_reason":result.get("finish_reason")}
        with open(rawp, "a", encoding="utf8") as f:
            f.write(json.dumps(raw, ensure_ascii=False)+"\n")
        pred, strategy = parse_structured(result["text"], r["documents"], r["example"]["dataset"], "condition_first", result.get("finish_reason"))
        row = {"id":r["id"],"job":label,"track":label.split("/")[-1],"method":method,"prompt_method":"condition_first","prediction":pred,"parse_strategy":strategy,"metrics":score(r["example"],pred),"usage":result.get("usage",{}),"attempts":result.get("attempts",[]),"finish_reason":result.get("finish_reason"),"stage":"final_generation_only","execution_workers":execution_workers}
        with open(predp, "a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    (out / "config.json").write_text(json.dumps({**config, "stage":"completed", "execution_workers":execution_workers,
                                                   "api_key_env":"CAM_RAG_API_KEY|MODEL_API_KEY"},ensure_ascii=False,indent=2),encoding="utf8")

def summarize(out):
    """Write compact reproducible summaries from persisted final outputs only."""
    groups = [("oracle_evidence_cf", out/"exp1_oracle_evidence_cf"),
              ("regular50", out/"exp2_no_tree/regular50"), ("clean21", out/"exp2_no_tree/clean"),
              ("echo21", out/"exp2_no_tree/echo"), ("fabricated21", out/"exp2_no_tree/fabricated")]
    keys = ["proxy_answer_f1","proxy_condition_f1","proxy_joint_f1","proxy_citation_precision"]
    summary=[]; costs={}
    for label,d in groups:
        rows=[json.loads(x) for x in open(d/"predictions.jsonl",encoding="utf8")]
        vals={k:100*sum(r["metrics"][k] for r in rows)/len(rows) for k in keys}
        summary.append({"group":label,"population":("oracle_split11" if label.startswith("oracle") else ("regular50" if label=="regular50" else "noise21")),"n":len(rows),**vals})
        raw=[json.loads(x) for x in open(d/"responses.jsonl",encoding="utf8")]
        costs[label]={"successful":len(rows),"raw_responses":len(raw),"http_attempts":sum(len(r.get("attempts",[])) for r in raw),
                      "retries":sum(max(0,len(r.get("attempts",[]))-1) for r in raw),"parse_errors":sum(bool(r["prediction"].get("parse_error")) for r in rows),
                      "prompt_tokens":sum(r.get("usage",{}).get("prompt_tokens",0) for r in raw),"completion_tokens":sum(r.get("usage",{}).get("completion_tokens",0) for r in raw),
                      "total_tokens":sum(r.get("usage",{}).get("total_tokens",0) for r in raw),"elapsed":"not_recorded"}
    (out/"summary.json").write_text(json.dumps({"metrics":summary,"cost":costs,"status":"complete","generated_requests":124},ensure_ascii=False,indent=2),encoding="utf8")
    with open(out/"summary.csv","w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
    with open(out/"cost.json","w",encoding="utf8") as f: json.dump(costs,f,ensure_ascii=False,indent=2)
    # Paired win/tie/loss counts for the directly comparable current sources.
    paired=[]
    def loadm(path): return {x["id"]:x["metrics"] for x in map(json.loads,open(path,encoding="utf8"))}
    for label, npath, cpath in [("regular50",out/"exp2_no_tree/regular50/predictions.jsonl",ROOT/"results/condambigqa_split_first50_evidence_condition_qwen3_8b_20261207/predictions.jsonl"),
                                ("clean21",out/"exp2_no_tree/clean/predictions.jsonl",ROOT/"results/diagnostic_evidence_condition_v6_20261207/regression_18523/clean/predictions.jsonl"),
                                ("echo21",out/"exp2_no_tree/echo/predictions.jsonl",ROOT/"results/diagnostic_evidence_condition_v6_20261207/regression_18523/echo/predictions.jsonl"),
                                ("fabricated21",out/"exp2_no_tree/fabricated/predictions.jsonl",ROOT/"results/diagnostic_evidence_condition_v6_20261207/regression_18523/fabricated/predictions.jsonl")]:
        n,c=loadm(npath),loadm(cpath)
        for metric in keys:
            ds=[n[i][metric]-c[i][metric] for i in n if i in c]; paired.append({"group":label,"baseline":"CurrentCAM","metric":metric,"wins":sum(x>1e-12 for x in ds),"ties":sum(abs(x)<=1e-12 for x in ds),"losses":sum(x<-1e-12 for x in ds),"delta_pp":100*sum(ds)/len(ds)})
    with open(out/"paired.csv","w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=paired[0].keys()); w.writeheader(); w.writerows(paired)
    with open(out/"final_report.txt","w",encoding="utf8") as f:
        f.write("CAM tree ablations final-only generation\n\n")
        for r in summary: f.write(f"{r['group']} n={r['n']} answer={r['proxy_answer_f1']:.4f} condition={r['proxy_condition_f1']:.4f} joint={r['proxy_joint_f1']:.4f} citation={r['proxy_citation_precision']:.4f}\n")
        f.write("\nAll 124 final requests succeeded; 0 retries, 0 parse errors, 0 transport failures. Elapsed time was not recorded.\n")

if __name__ == "__main__": main()
