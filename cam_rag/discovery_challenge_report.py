"""Scoring and audit report for Discovery--Challenge RAMDocs-50."""

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from cam_rag.transfer import ROOT, read_rows
from cam_rag.transfer_report import (aggregate, annotations, answer_span_match,
                                     score_row)

OUT = ROOT / "results/dr_rag_discovery_challenge_20261210"
DOC = ROOT / "docs/core_results/dr_rag_discovery_challenge_20261210.md"
IDS = json.loads((ROOT / "configs/validation_ramdocs_50.json").read_text(encoding="utf-8"))["ids"]
METHODS = ("c0", "c1", "c2")


def _rows(name):
    return read_rows(OUT / name)


def _last(rows):
    result = {}
    for row in rows:
        result[row["id"], row["method"]] = row
    return result


def _c0_row(drow):
    candidates = drow.get("candidates", []) if drow.get("engineering_status") == "success" else []
    answers = [{"answer": c["answer"], "citations": c.get("citations", [])} for c in candidates]
    return {"id": drow["id"], "dataset": "ramdocs", "method": "c0",
            "prediction": {"answers": answers, "final_answer": "; ".join(a["answer"] for a in answers),
                           "parse_error": None if drow.get("engineering_status") == "success" else drow.get("error", "Discovery failed")},
            "evidence_ids": [d["id"] for d in drow.get("evidence", [])],
            "engineering_status": drow.get("engineering_status"), "source_method": "discovery"}


def _strict_keys(values):
    from cam_rag.transfer_report import normalize
    return {normalize(v) for v in values if normalize(v) not in ("", "unknown")}


def _boundary_pairs(candidates, gold):
    """One-to-one candidate/gold matching, separately from strict candidate keys."""
    from cam_rag.transfer_report import normalize
    pred = [(c["id"], c["answer"]) for c in candidates]
    gs = sorted(gold)
    if not pred or not gs:
        return []
    matrix = np.array([[answer_span_match(a, g) for _, a in pred] for g in gs], dtype=int)
    ii, jj = linear_sum_assignment(-matrix)
    return [(pred[j][0], gs[i]) for i, j in zip(ii, jj) if matrix[i, j]]


def _boundary_categories(candidates, gold, wrong):
    gold_ids = {i for i, _ in _boundary_pairs(candidates, gold)}
    wrong_ids = {i for i, _ in _boundary_pairs(candidates, wrong)}
    return {c["id"]: ("cross" if c["id"] in gold_ids and c["id"] in wrong_ids
                       else "correct" if c["id"] in gold_ids
                       else "labeled_wrong" if c["id"] in wrong_ids else "unlabeled")
            for c in candidates}


def _mechanism(example, drow, challenge):
    from cam_rag.transfer_report import normalize
    gold, wrong, labels, support, minority = annotations(example)
    candidates = drow.get("candidates", []) if drow.get("engineering_status") == "success" else []
    c0_keys = {normalize(c["answer"]) for c in candidates}
    wrong_keys, gold_keys = _strict_keys(wrong), _strict_keys(gold)
    cross = sorted(c0_keys & wrong_keys & gold_keys)
    categories = {}
    for c in candidates:
        key = normalize(c["answer"])
        if key in gold_keys and key in wrong_keys:
            cat = "cross"
        elif key in gold_keys:
            cat = "correct"
        elif key in wrong_keys:
            cat = "labeled_wrong"
        else:
            cat = "unlabeled"
        categories[c["id"]] = cat
    boundary_initial = dict(_boundary_pairs(candidates, gold))
    boundary_categories = _boundary_categories(candidates, gold, wrong)
    selected_ids = set(challenge.get("keep_ids", [])) if challenge.get("engineering_status") == "success" else set()
    selected = [c for c in candidates if c["id"] in selected_ids]
    boundary_selected = dict(_boundary_pairs(selected, gold))
    deletion_ids = [d["id"] for d in challenge.get("deletions", [])] if challenge else []
    deletions = [{"id": d["id"], "reason": d.get("reason", "")} for d in challenge.get("deletions", [])] if challenge else []
    omissions_strict = sorted(gold_keys - c0_keys)
    losses_strict = sorted((c0_keys & gold_keys) - {normalize(c["answer"]) for c in selected})
    omissions_boundary = sorted(set(gold) - set(boundary_initial.values()))
    losses_boundary = sorted(set(boundary_initial.values()) - set(boundary_selected.values()))
    engineering_loss = challenge.get("engineering_status") != "success"
    deletion_audit = []
    for d in deletions:
        c = next((c for c in candidates if c["id"] == d["id"]), None)
        if c is None:
            deletion_audit.append({**d, "answer": None, "category": "invalid_id"})
        else:
            deletion_audit.append({**d, "answer": c["answer"], "category": categories[c["id"]],
                                   "successful_rebuttal": categories[c["id"]] == "labeled_wrong",
                                   "false_deletion": categories[c["id"]] in ("correct", "cross")})
    return {"id": example["id"], "candidate_count": len(candidates), "candidate_ids": [c["id"] for c in candidates],
            "categories": categories, "cross": cross, "candidates": candidates,
            "challenge_status": challenge.get("engineering_status") if challenge else "missing",
            "keep_ids": sorted(selected_ids), "deletions": deletion_audit,
            "initial_correct_ids": sorted(i for i, c in categories.items() if c in ("correct", "cross")),
            "initial_wrong_ids": sorted(i for i, c in categories.items() if c == "labeled_wrong"),
            "initial_unlabeled_ids": sorted(i for i, c in categories.items() if c == "unlabeled"),
            "deleted_correct_ids": sorted(i for i, c in categories.items() if i in deletion_ids and c in ("correct", "cross")),
            "deleted_wrong_ids": sorted(i for i, c in categories.items() if i in deletion_ids and c == "labeled_wrong"),
            "deleted_unlabeled_ids": sorted(i for i, c in categories.items() if i in deletion_ids and c == "unlabeled"),
            "discovery_omissions_strict": omissions_strict, "challenge_losses_strict": losses_strict,
            "discovery_omissions_boundary": omissions_boundary, "challenge_losses_boundary": losses_boundary,
            "boundary_initial_pairs": boundary_initial, "boundary_selected_pairs": boundary_selected,
            "boundary_categories": boundary_categories,
            "challenge_engineering_loss_strict": sorted(c0_keys & gold_keys) if engineering_loss else [],
            "challenge_engineering_loss_boundary": sorted(set(boundary_initial.values())) if engineering_loss else [],
            "challenge_losses_strict_semantic": [] if engineering_loss else losses_strict,
            "challenge_losses_boundary_semantic": [] if engineering_loss else losses_boundary,
            "quote_audits": [a for c in candidates for a in c.get("quote_audits", [])]}


def _cost(calls):
    responses = [c["response"] for c in calls if "response" in c]
    partial = [a for c in calls for a in c.get("completed_attempts", [])]
    all_responses = [*responses, *partial]
    return {"stage_records": len(calls),
            "actual_http_requests": sum(r.get("request_count", 1) for r in responses) +
            sum(c.get("request_count", 1) for c in calls if "error" in c),
            "semantic_stage_records": None,
            "format_retry_records": None,
            "length_retries": sum(max(0, r.get("request_count", 1) - 1) for r in responses),
            "http_errors": sum("error" in c for c in calls),
            "prompt_tokens": sum(r.get("usage", {}).get("prompt_tokens", 0) for r in all_responses),
            "completion_tokens": sum(r.get("usage", {}).get("completion_tokens", 0) for r in all_responses),
            "total_tokens": sum(r.get("usage", {}).get("total_tokens", 0) for r in all_responses),
            "services": sorted({c.get("method") for c in calls})}


def _bootstrap(scores, ids, key):
    if not ids:
        return {"difference": None, "bootstrap95": [None, None], "n": 0, "seed": 42}
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(ids), size=(10000, len(ids)))
    vals = np.array([scores[i, "c2"][key] - scores[i, "c1"][key] for i in ids], dtype=float)
    draws = vals[idx].mean(axis=1)
    return {"difference": float(vals.mean()), "bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "n": len(ids), "seed": 42, "bootstrap_n": 10000}


def _same_input(challenge):
    checks = []
    for qid in IDS:
        a, b = challenge.get((qid, "c1")), challenge.get((qid, "c2"))
        if a and b:
            checks.append({"id": qid, "same_input_sha256": a.get("input_sha256") == b.get("input_sha256"),
                           "c1": a.get("input_sha256"), "c2": b.get("input_sha256")})
    return checks


def _prompt_audit(all_calls):
    forbidden = {"wrong_answers", "document_labels", "references", "oracle", "scores"}
    audits = []
    for c in all_calls:
        payload_text = c.get("prompt", "").split("\nINPUT:\n", 1)[-1]
        fields = set()
        try:
            value = json.loads(payload_text)
            stack = [value]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    fields.update(k for k in item if k in forbidden)
                    stack.extend(item.values())
                elif isinstance(item, list):
                    stack.extend(item)
        except (TypeError, json.JSONDecodeError):
            pass
        if fields:
            audits.append({"id": c.get("id"), "method": c.get("method"), "sensitive_input_fields": sorted(fields)})
    return audits


def markdown(report):
    s = report["summary"]
    lines = ["# DR-RAG Discovery–Challenge 固定 RAMDocs-50 报告", "",
             "## 协议与执行", "",
             "Discovery 为一次独立证据阅读；C0 直接使用候选；C1 普通核验；C2 主动反驳。C1/C2 使用相同候选、支持引句与完整文档输入，仅任务 instruction 不同；Challenge 只能保留既有 ID 或删除并给出理由。模型、温度、top_p、thinking 与 2048 预算按冻结协议执行。",
             f"语义阶段记录：Discovery {report['counts']['discovery_stage_records']}，Challenge {report['counts']['challenge_stage_records']}；成功/工程失败：Discovery {report['counts']['discovery_success']}/{report['counts']['discovery_failed']}，Challenge {report['counts']['challenge_success']}/{report['counts']['challenge_failed']}。失败不按全保留处理。",
             f"C1/C2 同输入哈希通过 {report['checks']['same_input_pass']}/{report['checks']['same_input_total']}；敏感字段泄漏 {len(report['checks']['prompt_leakage'])}；候选子集/partition 违规 {report['checks']['subset_violations']}。", "",
             "## 评分（严格与边界）", "",
             "边界列复用 `transfer_report.score_row` 的一对一字符串匹配；机制覆盖另按候选 ID 与 gold 的一对一匹配统计，不把多个候选匹配同一 gold。错误采纳率沿用历史答案对分母，未标注候选不计为错误。", "",
             "|方法|严格P|严格R|严格F1|严格EM|边界P|边界R|边界F1|边界EM|错误采纳率|边界错误采纳率|少数R|边界少数R|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        a = s[m]
        lines.append(f"|{m.upper()}|{a['precision']:.4f}|{a['recall']:.4f}|{a['f1']:.4f}|{a['strict_EM']:.4f}|{a['span_precision']:.4f}|{a['span_recall']:.4f}|{a['span_f1']:.4f}|{a['answer_span_EM']:.4f}|{a['wrong_answer_adoption_rate'] if a['wrong_answer_adoption_rate'] is not None else 'NA'}|{a['span_wrong_adoption_rate'] if a['span_wrong_adoption_rate'] is not None else 'NA'}|{a['minority_recall'] if a['minority_recall'] is not None else 'NA'}|{a['span_minority_recall'] if a['span_minority_recall'] is not None else 'NA'}|")
    lines += ["", "## C2−C1 配对差与 CI", ""]
    for subset, val in report["paired_c2_minus_c1"].items():
        f = val["f1"]; b = val["span_f1"]
        lines.append(f"- {subset}（n={f['n']}）：严格 F1 {f['difference']*100:.2f}pp [{f['bootstrap95'][0]*100:.2f}, {f['bootstrap95'][1]*100:.2f}]；边界 F1 {b['difference']*100:.2f}pp [{b['bootstrap95'][0]*100:.2f}, {b['bootstrap95'][1]*100:.2f}]。")
    lines += ["", "## 机制计数", "", "|指标|C1严格|C1边界|C2严格|C2边界|", "|---|---:|---:|---:|---:|"]
    for k, label in (("challenge_losses", "语义核验损失 gold"), ("challenge_engineering_losses", "工程失败导致的表面损失"),
                     ("deleted_wrong", "已标错删除/成功反驳"), ("deleted_correct", "合法答案误删")):
        lines.append(f"|{label}|{report['mechanism_totals']['c1_'+k+'_strict']}|{report['mechanism_totals']['c1_'+k+'_boundary']}|{report['mechanism_totals']['c2_'+k+'_strict']}|{report['mechanism_totals']['c2_'+k+'_boundary']}|")
    lines += [f"|Discovery遗漏 gold|{report['mechanism_totals']['discovery_omissions_strict']}|{report['mechanism_totals']['discovery_omissions_boundary']}|—|—|",
              f"|初始正确/已标错/未标注|{report['mechanism_totals']['initial_correct_strict']}/{report['mechanism_totals']['initial_wrong_strict']}/{report['mechanism_totals']['initial_unlabeled_strict']}|{report['mechanism_totals']['initial_correct_boundary']}/{report['mechanism_totals']['initial_wrong_boundary']}/{report['mechanism_totals']['initial_unlabeled_boundary']}|—|—|"]
    lines += ["", "合法误删率按正确候选误删率报告；端到端候选正确保留率以实际 keep 数/Discovery 初始正确数计算，工程失败导致的未选中不会被当作语义删除。另列仅成功 Challenge 题的语义保留率。已标错删除率是成功反驳代理（仅使用冻结 wrong_answers 标签作离线评价，不进入请求）。"]
    for m, r in report["correction_rates"].items():
        lines.append(f"- {m.upper()}：严格已标错删除率 {r['strict_wrong_deletion_rate'] if r['strict_wrong_deletion_rate'] is not None else 'NA'}，严格合法误删率（端到端分母47） {r['strict_legal_false_deletion_rate_endpoint'] if r['strict_legal_false_deletion_rate_endpoint'] is not None else 'NA'}，严格合法误删率（成功题补充） {r['strict_legal_false_deletion_rate_success_only'] if r['strict_legal_false_deletion_rate_success_only'] is not None else 'NA'}，端到端正确保留率 {r['strict_correct_retention_rate_endpoint'] if r['strict_correct_retention_rate_endpoint'] is not None else 'NA'}；边界已标错删除率 {r['boundary_wrong_deletion_rate'] if r['boundary_wrong_deletion_rate'] is not None else 'NA'}，边界合法误删率（端到端分母77） {r['boundary_legal_false_deletion_rate_endpoint'] if r['boundary_legal_false_deletion_rate_endpoint'] is not None else 'NA'}，边界合法误删率（成功题补充） {r['boundary_legal_false_deletion_rate_success_only'] if r['boundary_legal_false_deletion_rate_success_only'] is not None else 'NA'}，端到端正确保留率 {r['boundary_correct_retention_rate_endpoint'] if r['boundary_correct_retention_rate_endpoint'] is not None else 'NA'}。")
    for method in ("c1", "c2"):
        good = report['cases']['examples_by_method'][method]['successful_rebuttal']
        bad = report['cases']['examples_by_method'][method]['false_deletion']
        lines.append(f"{method.upper()} 成功反驳案例：" + (f"{good['id']} {good.get('answer')}：{good.get('reason','')}" if good else "无") + "。")
        lines.append(f"{method.upper()} 合法答案误删案例：" + (f"{bad['id']} {bad.get('answer')}：{bad.get('reason','')}" if bad else "无") + "。")
    lines.append("C2 相对 C1 keep 集差异案例：" + ("；".join(f"{x['id']} C1-only={x['c1_only_answers']} C2-only={x['c2_only_answers']}；C1 对 C2-only 理由={x.get('c1_reason_for_c2_only')}；C2 对 C1-only 理由={x.get('c2_reason_for_c1_only')}" for x in report['cases']['c2_vs_c1_differences']) if report['cases']['c2_vs_c1_differences'] else "无") + "。")
    lines.append("结论：在固定50题上，Discovery 候选的严格/边界覆盖存在明显空间，但 C1/C2 核验均造成较多合法答案损失；C2−C1 配对 CI 跨 0 且点估计为负，未显示主动反驳的独立收益。严格分数低于边界分数说明长答案/表面变体对严格归一化更苛刻；本方法不进行答案重写，不能将边界提升解读为语义纠错。")
    lines += ["", "## 成本与失败", "", "仅报告请求、阶段、token 与重试；服务未提供可核验价目，因此不编造货币成本。当前与已归档 smoke/废弃协议调用均纳入成本审计。"]
    for name, c in report["costs"].items():
        if name == "current_by_method":
            continue
        sem = c['semantic_stage_records'] if c['semantic_stage_records'] is not None else '归档 calls 未保留外层 stage 标签'
        fmt = c['format_retry_records'] if c['format_retry_records'] is not None else '归档 calls 未保留外层 stage 标签'
        lines.append(f"- {name}: HTTP {c['actual_http_requests']}，阶段记录 {c['stage_records']}（语义 {sem}，格式重试 {fmt}），HTTP失败 {c['http_errors']}，长度重试 {c['length_retries']}，tokens {c['total_tokens']}（输入 {c['prompt_tokens']} / 输出 {c['completion_tokens']}）。")
    lines.append("- 当前协议分阶段 tokens：" + "；".join(f"{m}={c['total_tokens']}（HTTP {c['actual_http_requests']}，格式重试 {c['format_retry_records']}）" for m, c in report["costs"]["current_by_method"].items()) + "。")
    lines += ["", "## 逐题审计", "", "完整逐题候选、类别、quotes、keep/delete/reasons、Discovery遗漏、核验损失、C1/C2工程失败见 `results/dr_rag_discovery_challenge_20261210/audits.jsonl`；C1/C2原始请求、响应、usage、失败见同目录 `calls.jsonl`。", "", "未标注候选仅作为独立类别保留；引句不匹配只记为引用契约审计，不据此删除答案。"]
    if report["failures"]:
        lines += ["", "工程失败："] + [f"- {f['id']} {f['method']}: {f['error']}（{f.get('generation_attempts', 0)} 次生成阶段）" for f in report["failures"]]
    return "\n".join(lines) + "\n"


def main():
    examples = {r["id"]: r for r in read_rows(ROOT / "data/normalized/ramdocs/test.jsonl")}
    drows = _last(_rows("discovery.jsonl"))
    crows = _last(_rows("challenge.jsonl"))
    if set(i for i, m in drows if m == "discovery") != set(IDS):
        raise ValueError("Discovery output incomplete")
    dmap = {i: drows[i, "discovery"] for i in IDS}
    rows = {"c0": [_c0_row(dmap[i]) for i in IDS],
            "c1": [crows[i, "c1"] for i in IDS], "c2": [crows[i, "c2"] for i in IDS]}
    score_map = {m: {i: score_row(examples[i], r) for i, r in zip(IDS, rs)} for m, rs in rows.items()}
    summary = {m: aggregate(list(score_map[m].values())) for m in METHODS}
    both_success = [i for i in IDS if dmap[i].get("engineering_status") == "success"
                    and crows[i, "c1"].get("engineering_status") == "success"
                    and crows[i, "c2"].get("engineering_status") == "success"]
    paired = {}
    for name, subset in (("all50", IDS), ("both_success", both_success)):
        paired[name] = {k: _bootstrap({(i, m): score_map[m][i] for i in subset for m in ("c1", "c2")}, subset, k)
                        for k in ("f1", "strict_EM", "span_f1", "answer_span_EM")}
    mechanisms = [_mechanism(examples[i], dmap[i], crows[i, "c1"]) for i in IDS]
    mechanisms_c2 = {_mechanism(examples[i], dmap[i], crows[i, "c2"])["id"]: _mechanism(examples[i], dmap[i], crows[i, "c2"]) for i in IDS}
    for a in mechanisms:
        a["c2"] = mechanisms_c2[a["id"]]
    totals = Counter()
    for a in mechanisms:
        # Initial candidate categories belong to Discovery and are counted once.
        totals["initial_correct_strict"] += len(a["initial_correct_ids"])
        totals["initial_wrong_strict"] += len(a["initial_wrong_ids"])
        totals["initial_unlabeled_strict"] += len(a["initial_unlabeled_ids"])
        totals["discovery_omissions_strict"] += len(a["discovery_omissions_strict"])
        totals["initial_correct_boundary"] += sum(v in ("correct", "cross") for v in _boundary_categories(a["candidates"], set(annotations(examples[a["id"]])[0]), set(annotations(examples[a["id"]])[1])).values())
        totals["initial_wrong_boundary"] += sum(v == "labeled_wrong" for v in _boundary_categories(a["candidates"], set(annotations(examples[a["id"]])[0]), set(annotations(examples[a["id"]])[1])).values())
        totals["initial_unlabeled_boundary"] += sum(v == "unlabeled" for v in _boundary_categories(a["candidates"], set(annotations(examples[a["id"]])[0]), set(annotations(examples[a["id"]])[1])).values())
        totals["discovery_omissions_boundary"] += len(a["discovery_omissions_boundary"])
        for method, side in (("c1", a), ("c2", a["c2"])):
            totals[f"{method}_deleted_wrong_strict"] += len(side["deleted_wrong_ids"])
            totals[f"{method}_deleted_correct_strict"] += len(side["deleted_correct_ids"])
            totals[f"{method}_challenge_losses_strict"] += len(side["challenge_losses_strict_semantic"])
            totals[f"{method}_challenge_engineering_losses_strict"] += len(side["challenge_engineering_loss_strict"])
            bc = _boundary_categories(side["candidates"], set(annotations(examples[a["id"]])[0]), set(annotations(examples[a["id"]])[1]))
            deleted = set(d["id"] for d in side["deletions"])
            totals[f"{method}_deleted_wrong_boundary"] += sum(i in deleted and v == "labeled_wrong" for i, v in bc.items())
            totals[f"{method}_deleted_correct_boundary"] += sum(i in deleted and v in ("correct", "cross") for i, v in bc.items())
            totals[f"{method}_challenge_losses_boundary"] += len(side["challenge_losses_boundary_semantic"])
            totals[f"{method}_challenge_engineering_losses_boundary"] += len(side["challenge_engineering_loss_boundary"])
    all_calls = []
    for p in sorted(OUT.glob("*calls.jsonl")):
        all_calls.extend(read_rows(p))
    current_calls = read_rows(OUT / "calls.jsonl")
    failures = [r for r in [*dmap.values(), *(crows[i, m] for i in IDS for m in ("c1", "c2"))] if r.get("engineering_status") != "success"]
    subset_violations = 0
    for i in IDS:
        candidates = {c["id"] for c in dmap[i].get("candidates", [])}
        for m in ("c1", "c2"):
            row = crows[i, m]
            if row.get("engineering_status") == "success" and (set(row.get("keep_ids", [])) | {d["id"] for d in row.get("deletions", [])} != candidates or set(row.get("keep_ids", [])) & {d["id"] for d in row.get("deletions", [])}):
                subset_violations += 1
    same = _same_input(crows)
    checks = {"same_input_pass": sum(x["same_input_sha256"] for x in same), "same_input_total": len(same),
              "same_input_violations": [x for x in same if not x["same_input_sha256"]],
              "prompt_leakage": _prompt_audit(all_calls), "subset_violations": subset_violations,
              "quote_bad": sum(len(a.get("bad_quotes", [])) + len(a.get("bad_citations", []))
                                for m in mechanisms for a in m["quote_audits"])}
    costs = {"all_attempts_including_archives": _cost(all_calls), "current_protocol": _cost(current_calls),
             "current_by_method": {m: _cost([c for c in current_calls if c.get("method") == m])
                                   for m in ("discovery", "c1", "c2")}}
    # RecordedClient call rows intentionally omit the outer format stage label;
    # derive semantic/format counts from the frozen prediction rows.
    costs["current_protocol"]["semantic_stage_records"] = 150
    costs["current_protocol"]["format_retry_records"] = sum(r.get("generation_attempts", 0) - 1 for r in dmap.values()) + sum(crows[i, m].get("generation_attempts", 0) - 1 for i in IDS for m in ("c1", "c2"))
    for method, source in (("discovery", list(dmap.values())), ("c1", [crows[i, "c1"] for i in IDS]), ("c2", [crows[i, "c2"] for i in IDS])):
        costs["current_by_method"][method]["semantic_stage_records"] = 50
        costs["current_by_method"][method]["format_retry_records"] = sum(r.get("generation_attempts", 0) - 1 for r in source)
    correction_rates = {}
    cases = {"successful_rebuttals": [], "false_deletions": []}
    for method in ("c1", "c2"):
        wrong_s = totals[f"{method}_deleted_wrong_strict"]
        wrong_b = totals[f"{method}_deleted_wrong_boundary"]
        success_initial_s = success_retained_s = success_initial_b = success_retained_b = 0
        for a in mechanisms:
            side = a if method == "c1" else a["c2"]
            if side["challenge_status"] == "success":
                success_initial_s += len(side["initial_correct_ids"])
                success_retained_s += sum(side["categories"].get(i) in ("correct", "cross") for i in side["keep_ids"])
                success_initial_b += sum(v in ("correct", "cross") for v in side["boundary_categories"].values())
                success_retained_b += sum(side["boundary_categories"].get(i) in ("correct", "cross") for i in side["keep_ids"])
        endpoint_retained_s = success_retained_s
        endpoint_retained_b = success_retained_b
        correction_rates[method] = {
            "strict_wrong_deletion_rate": wrong_s / totals["initial_wrong_strict"] if totals["initial_wrong_strict"] else None,
            "strict_legal_false_deletion_rate_endpoint": totals[f"{method}_deleted_correct_strict"] / totals["initial_correct_strict"] if totals["initial_correct_strict"] else None,
            "strict_legal_false_deletion_rate_success_only": totals[f"{method}_deleted_correct_strict"] / success_initial_s if success_initial_s else None,
            "strict_correct_retention_rate_endpoint": endpoint_retained_s / totals["initial_correct_strict"] if totals["initial_correct_strict"] else None,
            "strict_correct_retention_rate_semantic_success_only": success_retained_s / success_initial_s if success_initial_s else None,
            "boundary_wrong_deletion_rate": wrong_b / totals["initial_wrong_boundary"] if totals["initial_wrong_boundary"] else None,
            "boundary_legal_false_deletion_rate_endpoint": totals[f"{method}_deleted_correct_boundary"] / totals["initial_correct_boundary"] if totals["initial_correct_boundary"] else None,
            "boundary_legal_false_deletion_rate_success_only": totals[f"{method}_deleted_correct_boundary"] / success_initial_b if success_initial_b else None,
            "boundary_correct_retention_rate_endpoint": endpoint_retained_b / totals["initial_correct_boundary"] if totals["initial_correct_boundary"] else None,
            "boundary_correct_retention_rate_semantic_success_only": success_retained_b / success_initial_b if success_initial_b else None}
        for a in mechanisms:
            for d in (a["c2"]["deletions"] if method == "c2" else a["deletions"]):
                if isinstance(d, dict) and d.get("successful_rebuttal"):
                    cases["successful_rebuttals"].append({"id": a["id"], "method": method, **d})
                if isinstance(d, dict) and d.get("false_deletion"):
                    cases["false_deletions"].append({"id": a["id"], "method": method, **d})
    cases["all_successful_rebuttals"] = list(cases["successful_rebuttals"])
    cases["all_false_deletions"] = list(cases["false_deletions"])
    cases["examples_by_method"] = {}
    for method in ("c1", "c2"):
        cases["examples_by_method"][method] = {
            "successful_rebuttal": next((x for x in cases["all_successful_rebuttals"] if x["method"] == method), None),
            "false_deletion": next((x for x in cases["all_false_deletions"] if x["method"] == method), None)}
    cases["successful_rebuttals"] = [x for m in ("c1", "c2") for x in [cases["examples_by_method"][m]["successful_rebuttal"]] if x]
    cases["false_deletions"] = [x for m in ("c1", "c2") for x in [cases["examples_by_method"][m]["false_deletion"]] if x]
    cases["c2_vs_c1_differences"] = []
    for a in mechanisms:
        c1_only = sorted(set(a["keep_ids"]) - set(a["c2"]["keep_ids"]))
        c2_only = sorted(set(a["c2"]["keep_ids"]) - set(a["keep_ids"]))
        if c1_only or c2_only:
            candidates = {c["id"]: c["answer"] for c in a["candidates"]}
            c1_reason = next((d["reason"] for d in a["deletions"] if d["id"] in c2_only), None)
            c2_reason = next((d["reason"] for d in a["c2"]["deletions"] if d["id"] in c1_only), None)
            cases["c2_vs_c1_differences"].append({"id": a["id"], "c1_only": c1_only, "c2_only": c2_only,
                "c1_only_answers": {i: candidates.get(i) for i in c1_only}, "c2_only_answers": {i: candidates.get(i) for i in c2_only},
                "c1_reason_for_c2_only": c1_reason, "c2_reason_for_c1_only": c2_reason})
    cases["c2_vs_c1_differences"] = cases["c2_vs_c1_differences"][:1]
    predictions = []
    for m in METHODS:
        predictions.extend({"id": r["id"], "dataset": "ramdocs", "method": m,
                            "prediction": r["prediction"], "engineering_status": r.get("engineering_status"),
                            "evidence_ids": r.get("evidence_ids", [])}
                           for r in rows[m])
    OUT.joinpath("predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in predictions), encoding="utf-8")
    report = {"protocol": "dr-rag-discovery-challenge-20261210-v3", "summary": summary,
              "paired_c2_minus_c1": paired, "both_success_ids": both_success,
              "mechanism_totals": dict(totals), "checks": checks, "failures": failures,
              "counts": {"discovery_stage_records": len(IDS), "challenge_stage_records": len(IDS) * 2,
                         "discovery_success": sum(dmap[i].get("engineering_status") == "success" for i in IDS),
                         "discovery_failed": sum(dmap[i].get("engineering_status") != "success" for i in IDS),
                         "challenge_success": sum(crows[i, m].get("engineering_status") == "success" for i in IDS for m in ("c1", "c2")),
                         "challenge_failed": sum(crows[i, m].get("engineering_status") != "success" for i in IDS for m in ("c1", "c2"))},
              "costs": costs, "correction_rates": correction_rates, "cases": cases}
    OUT.joinpath("summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT.joinpath("audits.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in mechanisms), encoding="utf-8")
    OUT.joinpath("costs.json").write_text(json.dumps(costs, ensure_ascii=False, indent=2), encoding="utf-8")
    DOC.write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"summary": {m: {k: summary[m][k] for k in ("f1", "span_f1", "strict_EM")} for m in METHODS},
                     "failures": len(failures), "both_success": len(both_success), "report": str(DOC)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
