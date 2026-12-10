"""V3.1 joint evidence arbitration and Claim-local generation index."""

import json
import copy
from jsonschema import validate, ValidationError

from cam_rag.baselines.prompts import answer_contract, fragments
from cam_rag.method.claims import grounded_span
from cam_rag.method.config import StageOutputError
from cam_rag.method.conflicts import answer_key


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
RELATION = obj({"claim_ids": {"type": "array", "items": STRING, "minItems": 2},
                "relation": enum("equivalent", "coexist", "contradiction", "uncertain"),
                "resolution": enum("resolved", "unresolved", "not_needed"),
                "evidence_ids": IDS, "reason": STRING})


def joint_schema(claims, documents, tables, recover=False):
    check = obj({k: v for k, v in CHECK['properties'].items() if k != 'claim_id'})
    sentence_ids = [sid for table in tables.values() for sid in table]
    ids = {"type": "array", "items": enum(*sentence_ids) if sentence_ids else STRING,
           "minItems": 1, "uniqueItems": True}
    recovery = obj({"answer": STRING, "statement": STRING, "condition": STRING,
                    "sentence_ids": ids, **check['properties']})
    relation = copy.deepcopy(RELATION)
    relation['properties']['claim_ids']['items'] = enum(*(c['id'] for c in claims)) if claims else STRING
    relation['properties']['claim_ids']['uniqueItems'] = True
    relation['properties']['evidence_ids'] = ids
    return obj({"question_constraints": STRING, "answer_type": STRING,
                "checks": obj({c['id']: check for c in claims}),
                "recovered": {"type": "array", "items": recovery,
                              **({} if recover and sentence_ids else {"maxItems": 0})},
                "relations": {"type": "array", "items": relation,
                              **({} if len(claims) >= 2 and sentence_ids else {"maxItems": 0})}})


def joint_prompt(example, documents, claims, clusters, tables, recover=False):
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
            + ("Recover omitted answers with sentence_ids and the SAME applicability/support/verdict/reason checks. "
               if recover else "Recovery is disabled: recovered must be []. ")
            + "checks is an object keyed by EVERY supplied Claim ID, exactly once. "
            "Cite only globally unique sentence IDs in recovered.sentence_ids and relations.evidence_ids; "
            "the program derives source IDs. Never invent missing citations. Relations reference only initial Claim IDs. "
            "Include relationships needed to explain answer differences and ALL contradictions. "
            "Do not manufacture a relation when none exists. "
            "For FaithEval inconsistent, report original context contradictions, even when one side seems "
            "implausible; do not turn the task into truth selection. "
            "Return JSON matching the supplied schema; concise reasons.\n"
            + json.dumps({"question": example["query"], "task": example["task"],
                          "query_context": example.get("query_context", {}),
                          "evidence_strength": "cluster weights are auxiliary only, never truth probabilities",
                          "answer_clusters": clusters,
                          "claims": [{k: c[k] for k in ("id", "source_id", "answer", "statement", "condition", "sentence_ids")}
                                     for c in claims], "sources": sources}, ensure_ascii=False))


def materialize_joint(data, claims, documents, tables, recover=False, legacy=False):
    """Reject individual components; absent/invalid checks never establish validity."""
    schema = joint_schema(claims, documents, tables, recover)
    by_id = {c["id"]: c for c in claims}
    docs = {d["id"]: d for d in documents}
    owners = {sid: did for did, table in tables.items() for sid in table}
    if len(owners) != sum(map(len, tables.values())):
        raise StageOutputError("Sentence IDs are not globally unique")
    audit = {"rejected": [], "missing_checks": [], "accepted_checks": 0}

    def reject(kind, item, reason):
        audit["rejected"].append({"component": kind, "item": item, "reason": reason})

    for field in ("question_constraints", "answer_type"):
        if not isinstance(data.get(field), str):
            reject(field, data.get(field), "Missing or invalid string")
    for field in ("recovered", "relations"):
        if field not in data:
            reject(field, None, "Missing component")
    for field in data.keys() - schema["properties"].keys():
        reject("extra_field", {field: data[field]}, "Unexpected top-level field")

    def checked(item):
        validate(item, obj({k: v for k, v in CHECK["properties"].items() if k != "claim_id"}))
        if not item["reason"].strip():
            raise ValueError("Empty evidence-based reason")
        if item["verdict"] == "active" and (item["applicability"] != "applicable" or item["support"] != "supported"):
            raise ValueError("Active requires applicable and supported")
        return item

    raw = data.get("checks", {})
    # Old arrays are accepted only for explicitly labelled offline replay.
    duplicates = set()
    if legacy and isinstance(raw, list):
        grouped = {}
        for item in raw:
            cid = item.get("claim_id")
            if cid in grouped:
                duplicates.add(cid)
            grouped[cid] = {k: v for k, v in item.items() if k != "claim_id"}
        raw = grouped
    if not isinstance(raw, dict):
        reject("checks", raw, "Expected Claim-keyed object")
        raw = {}
    checks = []
    for cid in by_id:
        try:
            if cid not in raw or cid in duplicates:
                raise ValueError("Missing or duplicate check")
            item = checked(raw[cid])
            audit["accepted_checks"] += 1
        except (ValidationError, ValueError) as error:
            reject("check", raw.get(cid), f"{cid}: {error.message if isinstance(error, ValidationError) else error}")
            audit["missing_checks"].append(cid)
            item = {"applicability": "uncertain", "support": "uncertain", "verdict": "uncertain",
                    "reason": "Missing or invalid check; not verified"}
        checks.append({**item, "claim_id": cid})
    for cid in raw.keys() - by_id.keys():
        reject("check", {cid: raw[cid]}, "Unknown Claim ID")
    recovered = []
    items = data.get("recovered", [])
    if not isinstance(items, list):
        reject("recovered", items, "Expected array")
        items = []
    for i, item in enumerate(items, 1):
        try:
            if not recover:
                raise ValueError("Recovery disabled")
            validate(item, schema["properties"]["recovered"]["items"])
            state = checked({k: item[k] for k in CHECK["properties"] if k != "claim_id"})
            if not item["answer"].strip() or not item["statement"].strip():
                raise ValueError("Empty recovered answer/statement")
            sources = {owners[sid] for sid in item["sentence_ids"]}
            if len(sources) != 1:
                raise ValueError("Recovered Claim spans multiple sources")
            did = next(iter(sources))
            key = answer_key(item["answer"])
            if any(answer_key(c["answer"]) == key for c in [*claims, *recovered]):
                raise ValueError("Duplicate existing/recovered answer; preserve existing states")
            # This protocol's conflict relations cover initial IDs only. A locally
            # supported recovery has not completed that arbitration and cannot be active.
            if state['verdict'] == 'active':
                state = {**state, 'verdict': 'uncertain',
                         'reason': 'Recovery awaits conflict arbitration; ' + state['reason']}
                audit.setdefault('deferred_recoveries', []).append(f'R{i}')
            ids, span = grounded_span(item["sentence_ids"], tables[did])
            d = docs[did]
            recovered.append({**item, **state, "id": f"R{i}", "source_id": did, "sentence_ids": ids,
                              "support_span": span, "text": d["text"], "title": d["title"],
                              "retrieval_score": d["retrieval_score"], "sentence_table": tables[did],
                              "satisfies_all_constraints": state["applicability"] == "applicable",
                              "constraint_violation": ""})
            checks.append({**state, "claim_id": f"R{i}"})
        except (ValidationError, ValueError) as error:
            reject("recovery", item, error.message if isinstance(error, ValidationError) else str(error))
    relations = []
    items = data.get("relations", [])
    if not isinstance(items, list):
        reject("relations", items, "Expected array")
        items = []
    for original in items:
        try:
            item = copy.deepcopy(original)
            validate(item, RELATION if legacy else schema["properties"]["relations"]["items"])
            if not set(item["claim_ids"]) <= set(by_id) or len(set(item["claim_ids"])) < 2:
                raise ValueError("Invalid relation Claim references")
            refs = item["evidence_ids"]
            if legacy and set(refs) <= set(docs):
                item["source_ids"] = refs
            else:
                if not set(refs) <= set(owners):
                    raise ValueError("Invalid relation sentence references")
                item["source_ids"] = list(dict.fromkeys(owners[sid] for sid in refs))
            if not item["reason"].strip():
                raise ValueError("Empty relation reason")
            if item["relation"] == "contradiction" and item["resolution"] == "not_needed":
                raise ValueError("Contradiction requires resolution status")
            relations.append(item)
        except (ValidationError, ValueError) as error:
            reject("relation", original, error.message if isinstance(error, ValidationError) else str(error))
    unresolved = {cid for r in relations if r["relation"] == "contradiction" and r["resolution"] == "unresolved"
                  for cid in r["claim_ids"]}
    for check in checks:
        if check["claim_id"] in unresolved and check["applicability"] == "applicable" and check["support"] == "supported":
            check["verdict"] = "uncertain"
    data.update(checks=checks, relations=relations, component_audit=audit)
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
                        **states.get(c["id"], {"verdict": "uncertain", "reason": "No valid check"})}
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
            "Never invent a scope to reconcile contradictions. "
            "For FaithEval inconsistent, report conflict whenever original context contradicts or has multiple answers, "
            "regardless of plausibility or exclusion. "
            'Return exactly one JSON object matching the schema, no prose or extra objects. '
            'Use short answers and cite only Fragment X labels.\n' + answer_contract(example))


def run_flat(example, documents, claims, tables, active, trace, request, variant, generation_budget, recover=False):
    from cam_rag.method.output_protocol import format_request, final_schema
    trace.update(method_version="v3.1", variant=variant, protocol_revision="reliability-1",
                 generation_mode="flat_evidence_index", arbitration_applied_to_generation=True,
                 tree_enabled=False, generation_contract="task_native", recovery_enabled=recover,
                 citation_policy="sentence-id-derived-sources",
                 fallback=trace.get("claim_extraction_failed", False))
    trace["prompt_versions"]["generation"] = "flat-schema-reliability-1"
    if variant in ("a1", "a2"):
        trace["abduction_skipped"] = True
        trace["joint_evidence_cluster_ids"] = [c["id"] for c in trace["answer_clusters"]]
        trace["joint_evidence_claim_ids"] = [c["id"] for c in claims]
        trace["prompt_versions"]["arbitration"] = "joint-keyed-checks-reliability-1"
        if variant == "a2":
            from cam_rag.method.verification import split_arbitration
            data, recovered = split_arbitration(example, documents, claims, tables, trace, request, recover)
            trace["prompt_versions"]["arbitration"] = "verification-then-conflict-a2-1"
        else:
            schema = joint_schema(claims, documents, tables, recover)
            prompt = joint_prompt(example, documents, claims, trace["answer_clusters"], tables, recover)
            # Wire schema constrains generation. Local validation permits partial acceptance.
            data, _ = format_request(request, trace, "joint_evidence_arbitration", prompt, 4096, schema,
                                     {"type": "object"})
            trace["joint_evidence_raw"] = copy.deepcopy(data)
            recovered = materialize_joint(data, claims, documents, tables, recover)
        trace["joint_evidence"] = data
        trace["arbitration_success"] = (data["component_audit"]["accepted_checks"] == len(claims)
                                        and not data["component_audit"]["rejected"])
        trace["arbitration_partial"] = bool(data["component_audit"]["rejected"])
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
    _, response = format_request(request, trace, "flat_generation", prompt, generation_budget,
                                 final_schema(example, documents))
    return response
