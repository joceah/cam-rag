"""Cluster-representative abduction with ordinary JSON and post-hoc grounding."""

import calendar
import json
from collections import Counter
from itertools import combinations

from jsonschema import ValidationError, validate
import re
from datetime import date

from cam_rag.method.config import StageOutputError

COMPACT_JSON_INSTRUCTION = (
    "Output COMPACT JSON: no indentation or line breaks outside string values. "
    "Write every required field and close the JSON object immediately after all required fields; do not continue with whitespace.")

ABDUCTION_SCHEMA = {"type": "object", "properties": {
    "is_conflict": {"type": "boolean"},
    "relation": {"type": "string", "enum": ["Conditional", "Temporal", "Noise"]},
    **{k: {"type": "string", "maxLength": limit} for k, limit in (
        ("condition_a", 256), ("condition_b", 256), ("quote_a", 320), ("quote_b", 320),
        ("date_a", 10), ("date_b", 10), ("reason", 256))}},
    "required": ["is_conflict", "relation", "condition_a", "condition_b", "quote_a", "quote_b", "date_a", "date_b", "reason"],
    "additionalProperties": False}


JOINT_ABDUCTION_SCHEMA = {
    "type": "object", "properties": {"clusters": {"type": "array"}, "relations": {"type": "array"}},
    "required": ["clusters", "relations"], "additionalProperties": False}

JOINT_CLUSTER_SCHEMA = {"type": "object", "properties": {
    "cluster_id": {"type": "string"},
    "condition": ABDUCTION_SCHEMA["properties"]["condition_a"],
    "quote": ABDUCTION_SCHEMA["properties"]["quote_a"],
    "date": ABDUCTION_SCHEMA["properties"]["date_a"]},
    "required": ["cluster_id", "condition", "quote", "date"], "additionalProperties": False}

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
                                "passage_id": claim["source_id"], "answer": claim["answer"],
                                "statement": claim["statement"], "support_span": claim["quote"]})
    payload = {"representatives": representatives, "sources": list(sources.values())}
    ids = [v["cluster_id"] for v in selected]
    pairs = list(combinations(ids, 2))
    relation_example = {"a": ids[0], "b": ids[1], "is_conflict": True,
                        "relation": "Conditional", "reason": "Short source-based explanation"}
    return (f"Question: {query}\nCandidate clusters and original sources:\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\nRequired cluster IDs: " + json.dumps(ids)
            + "\nRequired unordered pairs: " + json.dumps(pairs)
            + '\nThe ONE root object has shape {"clusters":[],"relations":[]}; fill both arrays. '
              "Never repeat the root object or insert an unnamed object after the clusters array. "
            + f"Return exactly {len(ids)} cluster objects and {len(pairs)} relation objects. "
            + "One relation's JSON syntax is: " + json.dumps(relation_example, separators=(",", ":"))
            + '. This illustrates syntax only; choose the actual label from the sources. '
              'is_conflict MUST be unquoted JSON true or false; strings "true"/"false" are INVALID. '
            + "\n\nCompare ALL supplied answer clusters jointly, using only these sources. "
              "Return one compact JSON object, with exactly two arrays: clusters and relations. "
              "clusters: exactly one object for EACH supplied cluster_id, with string fields "
              "cluster_id, condition, quote, date. Give one consistent, concrete distinguishing condition "
              "per cluster, not a vague dimension such as 'different versions'. Examples: "
              "'in the 1998 animated series' versus 'in the 2015 live-action film'. "
              "Conditions must directly qualify the original question's target entity or relation; "
              "keep its explicit work, season, role, place and date binding. For a director question, "
              "screenwriters and producers are irrelevant, not alternative conditions. Never use "
              "source names, document IDs, 'according to document A/B', or invented facts as conditions. "
              "Keep each condition under 12 words; use empty condition if no grounded distinction exists. "
              "quote must be a SHORT VERBATIM original-source substring supporting the answer and scope, "
              "preferably at most 20 words. Do not paraphrase it. date is empty unless explicitly "
              "supported as YYYY, YYYY-MM or YYYY-MM-DD within quote. "
              "relations: exactly one object for EVERY unordered pair of supplied cluster IDs, "
              "with fields a, b (the two IDs), is_conflict (boolean), relation and reason (strings). "
              "Do not repeat pairs. Choose relation from Conditional, Temporal, Noise. "
              "Conditional means concrete text-supported contexts allow both answers to coexist; "
              "their cluster conditions must be nonempty and distinct. Temporal means the SAME "
              "prerequisite at two explicitly different, ordered dates, not merely different works "
              "or versions. Noise means incompatible facts under the same entity, role, time and "
              "prerequisite, with no grounded condition or date explaining the difference. "
              "If candidates agree, or an extracted answer concerns a different target or role, "
              "use is_conflict=false and relation=Noise; this must not remove evidence. "
              "For every is_conflict=true relation, both clusters require grounded quotes, including Noise. "
              "Never choose truth from world knowledge or majority alone. Keep reason under 8 words. "
              "Use no markdown or prose outside JSON. " + COMPACT_JSON_INSTRUCTION)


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
                for field in ("condition", "quote", "date"):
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


def date_interval(value):
    if not re.fullmatch(r"\d{4}(?:-\d{2})?(?:-\d{2})?", value):
        raise StageOutputError("Temporal dates must use YYYY, YYYY-MM, or YYYY-MM-DD")
    parts = [int(v) for v in value.split("-")]
    try:
        if len(parts) == 1:
            return date(parts[0], 1, 1), date(parts[0], 12, 31)
        if len(parts) == 2:
            return date(*parts, 1), date(*parts, calendar.monthrange(*parts)[1])
        return date(*parts), date(*parts)
    except ValueError as error:
        raise StageOutputError(f"Invalid temporal date: {value}") from error


def validate_attribution(data, pair, documents):
    """Check relation invariants and literal quotations; semantic entailment is not certified."""
    result = {**data, "pair": list(pair)}
    if not data["is_conflict"] and data["relation"] != "Noise":
        raise StageOutputError("A rejected answer divergence must use relation=Noise and is_conflict=false")
    if not data["is_conflict"]:
        return result
    for side, index in zip(("a", "b"), pair):
        quote = data[f"quote_{side}"].strip()
        source = documents[index]["title"] + "\n" + documents[index]["text"]
        if not quote or quote not in source:
            raise StageOutputError(f"Abduction quote_{side} is not a verbatim source span")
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
    else:
        intervals = []
        for side in ("a", "b"):
            value = data[f"date_{side}"]
            if not re.search(r"(?<!\d)" + re.escape(value) + r"(?!\d)", data[f"quote_{side}"]):
                raise StageOutputError("Temporal date is not supported by its source quote")
            intervals.append(date_interval(value))
        if intervals[0][1] < intervals[1][0]:
            result.update(older=pair[0], newer=pair[1])
        elif intervals[1][1] < intervals[0][0]:
            result.update(older=pair[1], newer=pair[0])
        else:
            raise StageOutputError("Temporal date intervals overlap; supersession is unverified")
    return result


def arbitrate(attributions, weights, clusters, margin, claims, query_date=None):
    """Noise compares cluster mass; Temporal removes only explicitly dated claims.

    A representative's date is not assumed to hold for every member of its answer
    cluster. Only the representative and members quoting the same date inherit
    its Temporal action. Noise actions cover the whole equivalent-answer cluster.
    """
    active, excluded = set(range(len(claims))), []
    groups = {i: members for members in clusters for i in members}
    as_of = date_interval(query_date) if query_date else None
    for item in attributions:
        if not item["is_conflict"] or item["relation"] != "Temporal":
            continue
        older, newer = item["older"], item["newer"]
        dates = dict(zip(item["pair"], (item["date_a"], item["date_b"])))
        removals = [(older, newer, "superseded")]
        if as_of:
            old_interval, new_interval = date_interval(dates[older]), date_interval(dates[newer])
            if as_of[1] < old_interval[0]:
                removals = [(older, newer, "future_of_query"), (newer, older, "future_of_query")]
            elif as_of[1] < new_interval[0]:
                removals = [(newer, older, "future_of_query")]
            elif as_of[0] < new_interval[1]:
                removals = []
        item["temporal_action"] = "retain_date_ambiguous" if not removals else [r[2] for r in removals]
        for removed, kept, reason in removals:
            for i in groups[removed]:
                same_date = re.search(r"(?<!\d)" + re.escape(dates[removed]) + r"(?!\d)", claims[i]["quote"])
                if i in active and (i == removed or same_date):
                    active.remove(i)
                    excluded.append({"index": i, "reason": reason, "by": kept})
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
