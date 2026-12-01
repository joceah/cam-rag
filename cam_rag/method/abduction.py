"""Cluster-representative abduction with ordinary JSON and post-hoc grounding."""

import calendar
import re
from datetime import date

from cam_rag.method.config import StageOutputError

COMPACT_JSON_INSTRUCTION = (
    "Output COMPACT JSON: no indentation or line breaks outside string values. "
    "Write every required field and close the object immediately after reason; do not continue with whitespace.")

ABDUCTION_SCHEMA = {"type": "object", "properties": {
    "is_conflict": {"type": "boolean"},
    "relation": {"type": "string", "enum": ["Conditional", "Temporal", "Noise"]},
    **{k: {"type": "string", "maxLength": limit} for k, limit in (
        ("condition_a", 256), ("condition_b", 256), ("quote_a", 320), ("quote_b", 320),
        ("date_a", 10), ("date_b", 10), ("reason", 256))}},
    "required": ["is_conflict", "relation", "condition_a", "condition_b", "quote_a", "quote_b", "date_a", "date_b", "reason"],
    "additionalProperties": False}


def abduction_prompt(query, a, b):
    candidates = ""
    if "answer" in a and "answer" in b:
        candidates = (f"Candidate A: {a['answer']}\nStatement A: {a['statement']}\n"
                      f"Candidate B: {b['answer']}\nStatement B: {b['statement']}\n"
                      "The two candidates may come from the SAME passage. Compare these answers, "
                      "checking their scopes against the original sources below.\n")
    return (f"Question: {query}\n{candidates}Evidence A:\n{a['title']}\n{a['text']}\n"
            f"Evidence B:\n{b['title']}\n{b['text']}\n\n"
            "Candidate answer extraction may be wrong. First check whether these texts support different answers to the question "
            "before specifying the context. If they agree, or do not address the question, set is_conflict=false, "
            "relation=Noise, and leave the condition/date/quote fields empty; no source will be discarded for this case. "
            "Otherwise set is_conflict=true and explain the difference using only these texts. Return one JSON object. "
            "Choose Conditional if text-supported contexts let both answers be correct. Legitimate conditions include "
            "different same-named works or entities, film versus TV versus game, adult versus child versions, "
            "filming location versus story setting, geography, and policy eligibility. These contextual differences "
            "are NOT factual noise. For example, an adult actor versus a child actor is Conditional, and a US show "
            "versus a same-named Polish show is Conditional, when both distinctions are in the texts. "
            "Keep all constraints explicitly stated in the question binding: a different entity, season or role "
            "that contradicts those constraints is irrelevant, not a new valid condition. "
            "Candidate conditions MUST directly qualify the target entity or relation asked by the original question. "
            "For a question about who directed a work, distinguish directors of different versions of that work; "
            "NEVER treat screenwriters, producers, or other unrelated roles as alternative conditions. "
            "If a candidate answers a different target or relation, set is_conflict=false and relation=Noise, "
            "with empty condition/date/quote fields; it is not a valid split and must not trigger evidence removal. "
            "condition_a and condition_b MUST be concrete, DISTINCT attribute VALUES that can directly qualify "
            "the original question as adverbial phrases, not the name of a dimension. "
            "NEGATIVE example: condition_a='different series', condition_b='different series' is forbidden. "
            "POSITIVE example: condition_a='in the 1998 animated series', "
            "condition_b='in the 2015 animated series'. Do not put both sides of a comparison into either field. "
            "For EVERY confirmed conflict, including Noise, supply a short verbatim supporting quote "
            "from each source for the assigned answer and, if applicable, its condition. "
            "Never use passage IDs, source names or 'according to document A/B' as conditions. "
            "If both claims concern the same entity, role, time and prerequisite but give incompatible facts, "
            "choose Noise; do not repeat the same condition on both sides. "
            "Choose Temporal only for the same prerequisite at two explicitly different dates; date_a/date_b "
            "must be literal YYYY, YYYY-MM or YYYY-MM-DD substrings in the corresponding quote. "
            "Use Noise if no grounded condition or ordered dates explain the conflict; do not decide truth from world knowledge. "
            "Return exactly these fields: is_conflict (boolean), relation (Conditional, Temporal or Noise), "
            "condition_a, condition_b, quote_a, quote_b, date_a, date_b, reason (all strings). "
            "Set unused condition/date strings to empty; empty quotes are allowed only when is_conflict=false. Keep reason brief. "
            + COMPACT_JSON_INSTRUCTION)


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
