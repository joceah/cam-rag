"""Contrast grounded local conditions across answer-cluster representatives."""

import json
import re
from collections import Counter
from itertools import combinations

from jsonschema import ValidationError, validate

from cam_rag.method.config import StageOutputError
from cam_rag.structured import json_blocks

NORMALIZATION_POLICY = "joint-id-grounding-component-recovery-format-retry-once-v1"

COMPACT_JSON_INSTRUCTION = (
    "Output COMPACT JSON: no indentation or line breaks outside string values. "
    "Write every required field and close the JSON object immediately after all required fields; do not continue with whitespace.")

ABDUCTION_SCHEMA = {"type": "object", "properties": {
    "is_conflict": {"type": "boolean"},
    "relation": {"type": "string", "enum": ["Conditional", "Noise"]},
    **{k: {"type": "string", "maxLength": limit} for k, limit in (
        ("condition_a", 256), ("condition_b", 256), ("claim_id_a", 160), ("claim_id_b", 160), ("reason", 256))}},
    "required": ["is_conflict", "relation", "condition_a", "condition_b", "claim_id_a", "claim_id_b", "reason"],
    "additionalProperties": False}


JOINT_ABDUCTION_SCHEMA = {
    "type": "object", "properties": {"clusters": {"type": "array"}, "relations": {"type": "array"}},
    "required": ["clusters", "relations"], "additionalProperties": False}

JOINT_CLUSTER_SCHEMA = {"type": "object", "properties": {
    "cluster_id": {"type": "string"},
    "claim_id": {"type": "string", "minLength": 1},
    "condition": ABDUCTION_SCHEMA["properties"]["condition_a"],
    },
    "required": ["cluster_id", "claim_id", "condition"], "additionalProperties": False}

JOINT_RELATION_SCHEMA = {"type": "object", "properties": {
    "a": {"type": "string"}, "b": {"type": "string"},
    "is_conflict": ABDUCTION_SCHEMA["properties"]["is_conflict"],
    "relation": ABDUCTION_SCHEMA["properties"]["relation"],
    "reason": ABDUCTION_SCHEMA["properties"]["reason"]},
    "required": ["a", "b", "is_conflict", "relation", "reason"], "additionalProperties": False}


def joint_abduction_prompt(query, selected, claims):
    sources, representatives = {}, []
    for item in selected:
        claim = claims[item["claim_index"]]
        sources[claim["source_id"]] = {"passage_id": claim["source_id"],
                                       "title": claim["title"], "text": claim["text"]}
        representatives.append({"cluster_id": item["cluster_id"], "weight": item["weight"],
                                "claim_id": claim["id"], "passage_id": claim["source_id"], "answer": claim["answer"],
                                "condition": claim["condition"],
                                "statement": claim["statement"], "support_span": claim["support_span"]})
    payload = {"representatives": representatives, "sources": list(sources.values())}
    ids = [v["cluster_id"] for v in selected]
    pairs = list(combinations(ids, 2))
    relation_example = {"a": ids[0], "b": ids[1], "is_conflict": True,
                        "relation": "Conditional", "reason": "Short source-based explanation"}
    return (f"Question: {query}\n"
            "HARD RULE 1 — CONSTRAINT VETO, BEFORE ANY CONDITION COMPARISON: verify that BOTH "
            "representatives and their original evidence strictly satisfy ALL explicit constraints in Q: "
            "entity/work, nationality, identity/role, place, competition/event, season/version and time, "
            "including first/last. If EITHER fails, immediately choose relation=Noise and "
            "is_conflict=false; splitting is forbidden, regardless of MDL benefit or different years/sources. "
            "A legal condition may only fill a dimension Q leaves unspecified, while preserving every "
            "existing constraint. Facts being simultaneously true does not make both valid answers to Q.\n"
            "Generic few-shot (illustrative facts, not evidence for the current question): "
            "Q: Who was the last British woman to win Tournament X? "
            "Ada is a British woman and its latest singles winner; Beth is a British woman and its "
            "latest doubles winner. Legal: Conditional, conditions 'in singles' / 'in doubles', "
            "because Q leaves the discipline unspecified and both retain British, woman, Tournament X and last. "
            "Cara is Australian and won Tournament X in a later year, or Dana is British but won Tournament Y. "
            "Ada versus Cara/Dana is illegal: Noise, is_conflict=false. Conditions 'in different years' "
            "or 'according to different sources' cannot repair nationality or event violations.\n\n"
            "Candidate clusters and original sources:\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\nRequired cluster IDs: " + json.dumps(ids)
            + "\nRequired unordered pairs: " + json.dumps(pairs)
            + '\nThe ONE root object has shape {"clusters":[],"relations":[]}; fill both arrays. '
              "Never repeat the root object or insert an unnamed object after the clusters array. "
            + f"Return exactly {len(ids)} cluster objects and {len(pairs)} relation objects. "
            + "One relation's JSON syntax is: " + json.dumps(relation_example, separators=(",", ":"))
            + '. This illustrates syntax only; choose the actual label from the sources. '
              'is_conflict MUST be unquoted JSON true or false; strings "true"/"false" are INVALID. '
            + "\n\nCompare the representatives' already-extracted local conditions jointly, alongside "
              "their answers and original support sentences. Induce distinguishing conditions from this "
              "evidence; do not work backwards from different answers to invent contexts. You may "
              "generalize, normalize or disambiguate local conditions only when the original text supports "
              "the result. An empty local condition is not a veto: inspect its original evidence for a "
              "supported scope; leave it empty if none exists. Local conditions belong to individual "
              "claims: an answer cluster can contain claims with different conditions. Never propagate "
              "a representative's condition to every claim in its answer cluster. "
              "Return one compact JSON object, with exactly two arrays: clusters and relations. "
              "clusters: exactly one object for EACH supplied cluster_id, with string fields "
              "cluster_id, claim_id, condition. Copy the supplied representative claim_id exactly; "
              "evidence is already sentence-grounded and will be recovered by ID in the backend. "
              "For each representative, give a concrete distinguishing condition only if grounded, "
              "using compatible values of one unspecified split dimension, "
              "not a vague dimension such as 'different versions'. Examples: "
              "'in the 1998 animated series' versus 'in the 2015 live-action film'. "
              "Conditions must directly qualify the original question's target entity or relation; "
              "keep its explicit work, season, role, place and date binding. For a director question, "
              "screenwriters and producers are irrelevant, not alternative conditions. Never use "
              "source names, document IDs, 'according to document A/B', or invented facts as conditions. "
              "Keep each condition under 12 words; use empty condition if no grounded distinction exists. "
              "Do not output quotes or support text. Use only the supplied cluster and claim IDs. "
              "relations: exactly one object for EVERY unordered pair of supplied cluster IDs, "
              "with fields a, b (the two IDs), is_conflict (boolean), relation and reason (strings). "
              "Do not repeat pairs. Choose relation from Conditional or Noise. "
              "Only after HARD RULE 1 passes, Conditional means concrete text-supported contexts "
              "allow both answers to answer Q under its original constraints; "
              "the induced conditions must have a real semantic distinction that explains the answer "
              "difference, not merely different wording. Their cluster conditions must be nonempty "
              "and distinct. Different source-supported "
              "times and versions are ordinary conditions; do not discard evidence just because it is older. "
              "Respect any time or version explicitly fixed by the question. Noise means incompatible "
              "facts under the same entity, role, time, version and prerequisite, with no grounded "
              "condition explaining the difference. "
              "If candidates agree, or an extracted answer concerns a different target or role, "
              "use is_conflict=false and relation=Noise; this must not remove evidence. "
              "For every is_conflict=true relation, both clusters must reference their supplied grounded claims, including Noise. "
              "Never choose truth from world knowledge or majority alone. Keep reason under 8 words. "
              "Use no markdown or prose outside JSON. " + COMPACT_JSON_INSTRUCTION)


def joint_abduction_schema(selected, claims):
    ids = [v["cluster_id"] for v in selected]
    cluster = {**JOINT_CLUSTER_SCHEMA, "properties": {
        **JOINT_CLUSTER_SCHEMA["properties"], "cluster_id": {"type": "string", "enum": ids},
        "claim_id": {"type": "string", "enum": [claims[v["claim_index"]]["id"] for v in selected]}}}
    relation = {**JOINT_RELATION_SCHEMA, "properties": {
        **JOINT_RELATION_SCHEMA["properties"],
        **{side: {"type": "string", "enum": ids} for side in ("a", "b")}}}
    pairs = len(ids) * (len(ids) - 1) // 2
    return {**JOINT_ABDUCTION_SCHEMA, "properties": {
        "clusters": {"type": "array", "items": cluster, "minItems": len(ids), "maxItems": len(ids)},
        "relations": {"type": "array", "items": relation, "minItems": pairs, "maxItems": pairs}}}


def _condition_entries(value, selected_ids):
    """Supported legacy metadata: keyed dicts, object lists, or input-ordered strings."""
    if isinstance(value, dict):
        if any(isinstance(item, dict) and item.get("cluster_id", key) != key
               for key, item in value.items()):
            raise StageOutputError("Keyed cluster conditions have conflicting IDs")
        return [dict(item, cluster_id=key) if isinstance(item, dict)
                else {"cluster_id": key, "condition": item} for key, item in value.items()]
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            if len(value) != len(selected_ids):
                raise StageOutputError("Condition list length does not match the selected clusters")
            return [{"cluster_id": key, "condition": condition} for key, condition in zip(selected_ids, value)]
        if all(isinstance(item, dict) for item in value):
            return [dict(item) for item in value]
    raise StageOutputError("Cluster conditions cannot be mapped to selected cluster IDs")


def normalize_joint_abduction(data, selected, claims):
    """Map explicit legacy conditions to the ID-based contract, without inventing facts."""
    if not isinstance(data, dict):
        raise StageOutputError("Abduction requires a complete JSON object")
    indices = {v["cluster_id"]: v["claim_index"] for v in selected}
    relations = data.get("relations")
    if relations is None and "relation" in data:
        relations = [data]
    if not isinstance(relations, list):
        raise StageOutputError("Abduction is missing a relations list")
    entries = []
    for field in ("clusters", "cluster_conditions", "conditions"):
        if field in data:
            entries = _condition_entries(data[field], list(indices))
            break
    if not entries:
        keyed = {key: data[key] for key in indices if key in data}
        if keyed:
            entries = _condition_entries(keyed, list(indices))
    if not entries and len(indices) == 2 and "condition_a" in data and "condition_b" in data:
        for side, key in zip(("a", "b"), indices):
            entry = {"cluster_id": data.get(side, key), "condition": data[f"condition_{side}"]}
            if f"claim_id_{side}" in data:
                entry["claim_id"] = data[f"claim_id_{side}"]
            entries.append(entry)
    derived, canonical_relations = {}, []
    for value in relations:
        if not isinstance(value, dict):
            canonical_relations.append(value)
            continue
        item = dict(value)
        if len(indices) == 2 and "condition_a" in item and "condition_b" in item:
            for side, key in zip(("a", "b"), indices):
                item.setdefault(side, key)
        for side in ("a", "b"):
            field = f"condition_{side}"
            if field in item:
                key = item.get(side)
                if not isinstance(key, str) or key not in indices:
                    raise StageOutputError("Pair conditions require known cluster IDs")
                condition = item[field]
                if key in derived and derived[key]["condition"] != condition:
                    raise StageOutputError("Conflicting pair conditions cannot be mapped to one cluster")
                entry = {"cluster_id": key, "condition": condition}
                if f"claim_id_{side}" in item:
                    entry["claim_id"] = item[f"claim_id_{side}"]
                previous = derived.get(key, {})
                if "claim_id" in previous:
                    if entry.get("claim_id", previous["claim_id"]) != previous["claim_id"]:
                        raise StageOutputError("Conflicting pair claim IDs cannot be mapped to one cluster")
                    entry["claim_id"] = previous["claim_id"]
                derived[key] = entry
        canonical_relations.append({key: value for key, value in item.items()
                                    if key not in {"condition_a", "condition_b", "quote_a", "quote_b",
                                                   "claim_id_a", "claim_id_b"}})
    existing = {entry["cluster_id"]: entry for entry in entries
                if isinstance(entry.get("cluster_id"), str)}
    for key, entry in derived.items():
        if key in existing and existing[key].get("condition") != entry["condition"]:
            raise StageOutputError("Cluster and pair conditions disagree")
        if key in existing and "claim_id" in entry:
            previous = existing[key].get("claim_id", entry["claim_id"])
            if previous != entry["claim_id"]:
                raise StageOutputError("Cluster and pair claim IDs disagree")
            existing[key]["claim_id"] = entry["claim_id"]
        if key not in existing:
            entries.append(entry)
    if not entries:
        raise StageOutputError("Abduction cluster conditions are missing")
    if "clusters" not in data and (any(not isinstance(entry.get("cluster_id"), str) for entry in entries)
                                    or {entry["cluster_id"] for entry in entries} != set(indices)):
        raise StageOutputError("Missing cluster conditions cannot be inferred")
    for entry in entries:
        entry.pop("quote", None)  # Legacy model copies never serve as evidence.
        key = entry.get("cluster_id")
        if isinstance(key, str) and key in indices:
            entry.setdefault("claim_id", claims[indices[key]]["id"])
    return {"clusters": entries, "relations": canonical_relations}


def parse_joint_abduction(text, selected, claims):
    """Recover complete components from a damaged outer wrapper, never truncated values."""
    values = [value for _, _, value in json_blocks(text)]
    components = [item for value in values for item in (value if isinstance(value, list) else [value])]
    metadata = [value for value in components
                if isinstance(value, dict) and isinstance(value.get("cluster_id"), str)]
    for value in values:
        if isinstance(value, dict) and "relations" in value:
            if "clusters" not in value and metadata:
                value = {**value, "clusters": metadata}
            return normalize_joint_abduction(value, selected, claims)
    relations = [value for value in components
                 if isinstance(value, dict) and isinstance(value.get("a"), str)
                 and isinstance(value.get("b"), str) and "relation" in value]
    ids = [value["cluster_id"] for value in selected]
    expected_pairs = {frozenset(pair) for pair in combinations(ids, 2)}
    if (len(metadata) == len(ids) and {v["cluster_id"] for v in metadata} == set(ids)
            and len(relations) == len(expected_pairs)
            and {frozenset((v["a"], v["b"])) for v in relations} == expected_pairs):
        return normalize_joint_abduction({"clusters": metadata, "relations": relations}, selected, claims)
    if len(values) == 1 and isinstance(values[0], dict) and "relation" in values[0]:
        return normalize_joint_abduction(values[0], selected, claims)
    raise StageOutputError("Abduction JSON cannot be mapped to complete clusters and relations")


def abduction_format_retry_prompt(query, text, selected, claims):
    mapping = [{"cluster_id": v["cluster_id"], "claim_id": claims[v["claim_index"]]["id"],
                "answer": claims[v["claim_index"]]["answer"]} for v in selected]
    return (f"Question: {query}\nRepair only the JSON format of the response below. "
            "Retain its conditions and Conditional/Noise decisions; do not invent facts or new decisions. "
            'Return one object {"clusters":[{"cluster_id":"...","claim_id":"...","condition":"..."}],'
            '"relations":[{"a":"...","b":"...","is_conflict":true,"relation":"Conditional","reason":"..."}]}. '
            "Include each supplied cluster once and each unordered pair once. Do not output quotes. "
            "Use unquoted JSON booleans.\nAllowed ID mapping: " + json.dumps(mapping, ensure_ascii=False)
            + "\nResponse to repair:\n" + text + "\n" + COMPACT_JSON_INSTRUCTION)


def validate_joint_abduction(data, selected, claims):
    """Validate components separately, then reuse the grounded pair invariants locally."""
    indices = {item["cluster_id"]: item["claim_index"] for item in selected}
    rejected, cluster_data = [], {}
    cluster_counts = Counter(v["cluster_id"] for v in data["clusters"]
                             if isinstance(v, dict) and isinstance(v.get("cluster_id"), str))
    for item in data["clusters"]:
        try:
            validate(item, JOINT_CLUSTER_SCHEMA)
            key = item["cluster_id"]
            if key not in indices:
                raise StageOutputError("Unknown cluster ID")
            if cluster_counts[key] != 1:
                raise StageOutputError("Duplicate cluster metadata")
            if item["claim_id"] != claims[indices[key]]["id"]:
                raise StageOutputError("Cluster claim_id must reference its supplied representative")
            cluster_data[key] = item
        except (ValidationError, StageOutputError) as error:
            reason = error.message if isinstance(error, ValidationError) else str(error)
            rejected.append({"kind": "cluster", "proposal": item, "reason": reason})
    for key in indices:
        if key not in cluster_counts:
            rejected.append({"kind": "cluster", "cluster_id": key, "proposal": None,
                             "reason": "Missing cluster metadata"})
    pair_counts = Counter(tuple(sorted((v["a"], v["b"]))) for v in data["relations"]
                          if isinstance(v, dict) and isinstance(v.get("a"), str)
                          and isinstance(v.get("b"), str))
    accepted = []
    for item in data["relations"]:
        try:
            validate(item, JOINT_RELATION_SCHEMA)
            a, b = item["a"], item["b"]
            if a == b or a not in indices or b not in indices:
                raise StageOutputError("Relation must reference two selected, distinct clusters")
            if pair_counts[tuple(sorted((a, b)))] != 1:
                raise StageOutputError("Duplicate cluster relation")
            if a not in cluster_data or b not in cluster_data:
                raise StageOutputError("Relation references missing or invalid cluster metadata")
            proposal = {"is_conflict": item["is_conflict"], "relation": item["relation"], "reason": item["reason"]}
            for side, key in (("a", a), ("b", b)):
                for field in ("condition", "claim_id"):
                    proposal[f"{field}_{side}"] = cluster_data[key][field]
            attribution = validate_attribution(proposal, (indices[a], indices[b]), claims)
            accepted.append({**attribution, "cluster_pair": [a, b]})
        except (ValidationError, StageOutputError) as error:
            reason = error.message if isinstance(error, ValidationError) else str(error)
            rejected.append({"kind": "relation", "proposal": item, "reason": reason})
    for a, b in combinations(indices, 2):
        if tuple(sorted((a, b))) not in pair_counts:
            rejected.append({"kind": "relation", "cluster_pair": [a, b], "proposal": None,
                             "reason": "Missing cluster relation"})
    return accepted, rejected


def validate_attribution(data, pair, documents):
    """Check relation/ID invariants and hydrate evidence from already-grounded claims."""
    if data["relation"] not in ABDUCTION_SCHEMA["properties"]["relation"]["enum"]:
        raise StageOutputError("Attribution relation must be Conditional or Noise")
    result = {**data, "pair": list(pair)}
    for side, index in zip(("a", "b"), pair):
        claim = documents[index]
        if data[f"claim_id_{side}"] != claim["id"]:
            raise StageOutputError(f"Abduction claim_id_{side} does not match its representative")
        result[f"quote_{side}"] = claim["support_span"]
    if not data["is_conflict"] and data["relation"] != "Noise":
        raise StageOutputError("A rejected answer divergence must use relation=Noise and is_conflict=false")
    if not data["is_conflict"]:
        return result
    if data["relation"] == "Noise":
        return result
    if data["relation"] == "Conditional":
        if not data["condition_a"].strip() or not data["condition_b"].strip():
            raise StageOutputError("Conditional attribution requires two nonempty conditions")
        if data["condition_a"].strip().casefold() == data["condition_b"].strip().casefold():
            raise StageOutputError("Conditional attribution repeated the same condition")
        for side in ("a", "b"):
            value = data[f"condition_{side}"].strip().casefold()
            if value in {documents[i]["id"].casefold() for i in pair} or re.search(
                    r"\b(?:according to (?:the )?(?:document|passage|source|fragment)|"
                    r"(?:document|passage|source|fragment) [ab12])\b", value):
                raise StageOutputError("Source labels cannot serve as split conditions")
            if value in {"medium", "year", "location", "series", "season", "role", "network", "production"} or re.fullmatch(
                    r"different (?:series|works|versions|productions|media|seasons|networks|entities|years)", value):
                raise StageOutputError("Conditional attribution named a dimension instead of a concrete value")
    return result


def arbitrate(attributions, weights, clusters, margin):
    """Remove lower-mass Noise clusters; retain Conditional evidence for splitting."""
    active, excluded = set(range(len(weights))), []
    groups = {i: members for members in clusters for i in members}
    for item in attributions:
        i, j = item["pair"]
        if not item["is_conflict"] or item["relation"] != "Noise" or i not in active or j not in active:
            continue
        wi, wj = (sum(float(weights[k]) for k in groups[a] if k in active) for a in (i, j))
        if abs(wi - wj) > margin:
            loser, winner = (i, j) if wi < wj else (j, i)
            for k in groups[loser]:
                if k in active:
                    active.remove(k)
                    excluded.append({"index": k, "reason": "lower_reliability_noise", "by": winner})
    return sorted(active), excluded
