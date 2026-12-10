"""V3.1 joint evidence arbitration and Claim-local generation index."""

import json

from cam_rag.baselines.prompts import answer_contract, fragments
from cam_rag.method.claims import grounded_span
from cam_rag.method.config import StageOutputError


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def enum(*values):
    return {"type": "string", "enum": list(values)}


STRING = {"type": "string"}
IDS = {"type": "array", "items": STRING, "minItems": 1}
CHECK = obj({"claim_id": STRING, "applicability": enum("applicable", "inapplicable", "uncertain"),
             "support": enum("supported", "unsupported", "uncertain"),
             "verdict": enum("active", "excluded", "uncertain"), "reason": STRING})
RECOVERY = obj({"answer": STRING, "statement": STRING, "condition": STRING,
                "source_id": STRING, "sentence_ids": IDS})
RELATION = obj({"claim_ids": {"type": "array", "items": STRING, "minItems": 2},
                "relation": enum("equivalent", "coexist", "contradiction", "uncertain"),
                "resolution": enum("resolved", "unresolved", "not_needed"),
                "evidence_ids": IDS, "reason": STRING})
JOINT_SCHEMA = obj({"question_constraints": STRING, "answer_type": STRING,
                    "checks": {"type": "array", "items": CHECK},
                    "recovered": {"type": "array", "items": RECOVERY},
                    "relations": {"type": "array", "items": RELATION}})


def joint_prompt(example, documents, claims, clusters, tables):
    sources = [{"id": d["id"], "title": d["title"], "sentences": tables[d["id"]]} for d in documents]
    return ("Joint Evidence Arbitration. Use only the supplied original evidence; no external facts.\n"
            "First identify the question's explicit entity, relation, qualifiers and required answer type. "
            "Check EVERY Claim, even if there is only one answer cluster or no initial claims. "
            "Separate applicability to the question from whether its statement is supported by its own text. "
            "Supported does not mean true: different texts may contradict. Exclude inapplicable or unsupported "
            "claims; exclude a supported but contradicted claim only with a concrete evidence-based resolution. "
            "Never decide truth by cluster weight, support count, retrieval rank or model memory. "
            "Weights are auxiliary evidence strength only. If texts provide no reliable resolution, keep BOTH "
            "sides uncertain and mark contradiction unresolved. Never invent conditions to reconcile them. "
            "Distinguish equivalent answers, legitimate coexistence under source-supported interpretations, "
            "and mutually exclusive facts in the SAME scope. Do not force all differences into conflicts. "
            "Inspect all sources for omitted valid answers satisfying the original question and answer type. "
            "Recover them with a short answer, statement, optional text-grounded condition, source_id and "
            "passage-local sentence_ids; no invented quotes. Recovered IDs will be R1,R2,... in list order; "
            "relations may reference these IDs. Include relationships needed to explain answer differences "
            "and ALL contradictions, citing source IDs. Do not manufacture a relation when none exists. "
            "For FaithEval inconsistent, report original context contradictions, even when one side seems "
            "implausible; do not turn the task into truth selection. "
            "Return JSON matching the supplied schema; concise reasons.\n"
            + json.dumps({"question": example["query"], "task": example["task"],
                          "query_context": example.get("query_context", {}),
                          "evidence_strength": "cluster weights are auxiliary only, never truth probabilities",
                          "answer_clusters": clusters,
                          "claims": [{k: c[k] for k in ("id", "source_id", "answer", "statement", "condition", "sentence_ids")}
                                     for c in claims], "sources": sources}, ensure_ascii=False))


def materialize_joint(data, claims, documents, tables):
    """Validate cross references and hydrate recoveries; no semantic truth from labels."""
    by_id = {c["id"]: c for c in claims}
    checks = data["checks"]
    if len(checks) != len(by_id) or {c["claim_id"] for c in checks} != set(by_id):
        raise StageOutputError("Joint arbitration must check every Claim exactly once")
    docs = {d["id"]: d for d in documents}
    recovered = []
    for i, item in enumerate(data["recovered"], 1):
        if item["source_id"] not in docs or not item["answer"].strip():
            raise StageOutputError("Recovered answer has invalid source or empty answer")
        try:
            ids, span = grounded_span(item["sentence_ids"], tables[item["source_id"]])
        except ValueError as error:
            raise StageOutputError(str(error)) from error
        d = docs[item["source_id"]]
        recovered.append({**item, "id": f"R{i}", "sentence_ids": ids, "support_span": span,
                          "text": d["text"], "title": d["title"], "retrieval_score": d["retrieval_score"],
                          "satisfies_all_constraints": True, "constraint_violation": "",
                          "sentence_table": tables[d["id"]]})
    all_ids = set(by_id) | {c["id"] for c in recovered}
    for relation in data["relations"]:
        if (not set(relation["claim_ids"]) <= all_ids or
                len(set(relation["claim_ids"])) < 2 or not set(relation["evidence_ids"]) <= set(docs)):
            raise StageOutputError("Joint relation contains invalid references")
        if relation["relation"] == "contradiction" and relation["resolution"] == "not_needed":
            raise StageOutputError("Contradiction requires resolved/unresolved status")
    for check in checks:
        if check["verdict"] == "active" and (check["applicability"] != "applicable" or check["support"] != "supported"):
            raise StageOutputError("Active Claim must be applicable and supported")
        if not check["reason"].strip():
            raise StageOutputError("Claim verdict requires an evidence-based reason")
    unresolved = {cid for r in data["relations"] if r["relation"] == "contradiction" and r["resolution"] == "unresolved"
                  for cid in r["claim_ids"]}
    for check in checks:
        if check["claim_id"] in unresolved and check["applicability"] == "applicable" and check["support"] == "supported":
            check["verdict"] = "uncertain"
    return recovered


def evidence_index(trace, claims, active, variant):
    if variant == "a0":
        states = {c["id"]: {"verdict": "active" if i in active else "excluded",
                             "reason": "retained by legacy arbitration" if i in active else "legacy lower_reliability_noise"}
                  for i, c in enumerate(claims)}
        relations = trace["attributions"]
    else:
        states = {c["claim_id"]: c for c in trace["joint_evidence"]["checks"]}
        relations = trace["joint_evidence"]["relations"]
        for relation in relations:
            if relation["relation"] == "contradiction" and relation["resolution"] == "unresolved":
                for cid in relation["claim_ids"]:
                    if cid not in states:
                        states[cid] = {"verdict": "uncertain", "reason": relation["reason"]}
    return {"claims": [{"claim_id": c["id"], "source_id": c["source_id"], "answer": c["answer"],
                        "statement": c["statement"], "condition": c["condition"],
                        "sentence_ids": c["sentence_ids"], "support_span": c["support_span"],
                        **states.get(c["id"], {"verdict": "active", "reason": "recovered from original evidence"})}
                       for c in claims], "relations": relations,
            "unresolved": trace.get("unresolved_noise", []) if variant == "a0" else
            [r for r in relations if r["resolution"] == "unresolved"]}


def flat_prompt(example, documents, index):
    return (f"Question: {example['query']}\nOriginal evidence:\n{fragments(documents)}\n"
            + "Evidence ID to citation label: " + json.dumps({d["id"]: f"Fragment {i+1}" for i, d in enumerate(documents)})
            + "\nStructured evidence index:\n" + json.dumps(index, ensure_ascii=False)
            + "\nUse the original text as factual support and consume the Claim-local arbitration states. "
            "Do not use an excluded Claim to justify an answer or reinstate that same rejected fact from raw text. "
            "An exclusion affects only that fact, never the whole document or other valid facts in it. "
            "Preserve supported active alternatives; equivalent answers need only one concise item. "
            "Unindexed original facts can supply omitted answers if they meet all explicit question constraints. "
            "Do not turn uncertain claims or unresolved contradictions into confidently established facts; "
            "briefly report unresolved alternatives in reasoning. Never invent a scope to reconcile contradictions. "
            "For FaithEval inconsistent, report conflict whenever original context contradicts or has multiple answers, "
            "regardless of plausibility or exclusion. "
            'Return one JSON object. First field "reasoning": short explanation of the evidence states used, '
            'then the final task field. Cite only Fragment X labels.\n' + answer_contract(example))


def run_flat(example, documents, claims, tables, active, trace, request, variant, generation_budget):
    trace.update(method_version="v3.1", variant=variant,
                 generation_mode="flat_evidence_index", arbitration_applied_to_generation=True,
                 tree_enabled=False, generation_contract="task_native",
                 citation_policy="claim-local-state-index-original-fragments-v3.1")
    trace["prompt_versions"]["generation"] = "flat-evidence-index-v3.1"
    if variant == "a1":
        trace["abduction_skipped"] = True
        trace["joint_evidence_cluster_ids"] = [c["id"] for c in trace["answer_clusters"]]
        trace["joint_evidence_claim_ids"] = [c["id"] for c in claims]
        trace["prompt_versions"]["arbitration"] = "joint-evidence-all-claims-reference-repair-v3.1"
    if variant == "a1":
        prompt = joint_prompt(example, documents, claims, trace["answer_clusters"], tables)
        trace["joint_evidence_repairs"] = []
        try:
            data, _ = request("joint_evidence_arbitration", prompt, 4096, JOINT_SCHEMA)
            recovered = materialize_joint(data, claims, documents, tables)
        except StageOutputError as error:
            invalid = trace["calls"][-1]["response"]["text"]
            trace["joint_evidence_repairs"].append({"error": str(error), "invalid_output": invalid})
            repair = (prompt + "\nThe previous response failed structural validation: " + str(error)
                      + "\nPrevious response:\n" + invalid
                      + "\nReturn a corrected COMPLETE JSON object. Check every source_id and sentence_id "
                        "against the original source tables; never invent or move a sentence ID to another "
                        "source. A recovered answer needs supporting original sentences. Correct invalid "
                        "references using the supplied text; withdraw a recovery if no actual support exists. "
                        "Do not change valid judgments merely to make the output different.")
            data, _ = request("joint_evidence_arbitration:reference_repair", repair, 4096, JOINT_SCHEMA)
            recovered = materialize_joint(data, claims, documents, tables)
        trace["joint_evidence"] = data
        trace["recovered_claims"] = recovered
        claims = [*claims, *recovered]
        trace["excluded"] = [{"claim_id": c["claim_id"], "reason": c["reason"],
                              "evidence_id": next(x["source_id"] for x in claims if x["id"] == c["claim_id"])}
                             for c in data["checks"] if c["verdict"] == "excluded"]
    index = evidence_index(trace, claims, active, variant)
    trace["evidence_index"] = index
    trace["active_claim_ids"] = [c["claim_id"] for c in index["claims"] if c["verdict"] == "active"]
    trace["uncertain_claim_ids"] = [c["claim_id"] for c in index["claims"] if c["verdict"] == "uncertain"]
    trace["unresolved_noise_forwarded"] = bool(index["unresolved"])
    prompt = flat_prompt(example, documents, index)
    _, response = request("flat_generation", prompt, generation_budget)
    return response
