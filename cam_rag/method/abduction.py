"""Conflict-pair abduction, grounded quotations, and three-way attribution."""

import calendar
import copy
import re
from datetime import date

from cam_rag.method.config import StageOutputError

ABDUCTION_SCHEMA = {"type": "object", "properties": {
    "is_conflict": {"type": "boolean"},
    "relation": {"type": "string", "enum": ["Conditional", "Temporal", "Noise"]},
    **{k: {"type": "string", "maxLength": limit} for k, limit in (
        ("condition_a", 256), ("condition_b", 256), ("quote_a", 320), ("quote_b", 320),
        ("date_a", 10), ("date_b", 10), ("reason", 256))}},
    "required": ["is_conflict", "relation", "condition_a", "condition_b", "quote_a", "quote_b", "date_a", "date_b", "reason"],
    "additionalProperties": False}


def abduction_prompt(query, a, b):
    return (f"Question: {query}\nEvidence A:\n{a['title']}\n{a['text']}\n"
            f"Evidence B:\n{b['title']}\n{b['text']}\n\n"
            "The local NLI detector may be wrong. First check whether these texts give different answers to the question "
            "before specifying the context. If they agree, or do not address the question, set is_conflict=false, "
            "relation=Noise, and leave the condition/date/quote fields empty; no source will be discarded for this case. "
            "Otherwise set is_conflict=true and explain the difference using only these texts. Return one JSON object. "
            "Choose Conditional if text-supported contexts let both answers be correct. Legitimate conditions include "
            "different same-named works or entities, film versus TV versus game, adult versus child versions, "
            "filming location versus story setting, geography, and policy eligibility. These contextual differences "
            "are NOT factual noise. For example, an adult actor versus a child actor is Conditional, and a US show "
            "versus a same-named Polish show is Conditional, when both distinctions are in the texts. "
            "Give the minimal DISTINCT condition_a and condition_b, and a short verbatim supporting quote from each text. "
            "If both claims concern the same entity, role, time and prerequisite but give incompatible facts, "
            "choose Noise; do not repeat the same condition on both sides. "
            "Choose Temporal only for the same prerequisite at two explicitly different dates; date_a/date_b "
            "must be literal YYYY, YYYY-MM or YYYY-MM-DD substrings in the corresponding quote. "
            "Use Noise if no grounded condition or ordered dates explain the conflict; do not decide truth from world knowledge. "
            "Set unused condition/date/quote strings to empty. Keep reason brief.")


def abduction_schema(a, b):
    """Constrain supporting quotes to literal source spans, rather than model paraphrases."""
    schema = copy.deepcopy(ABDUCTION_SCHEMA)
    for side, doc in (("a", a), ("b", b)):
        spans = [""]
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", doc["title"] + "\n" + doc["text"]):
            spans.extend(sentence[i:i+320].strip() for i in range(0, len(sentence), 320) if sentence[i:i+320].strip())
        schema["properties"][f"quote_{side}"]["enum"] = list(dict.fromkeys(spans))
    return schema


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
        raise StageOutputError("A rejected NLI conflict must use relation=Noise and is_conflict=false")
    if data["relation"] == "Noise":
        return result
    for side, index in zip(("a", "b"), pair):
        quote = " ".join(data[f"quote_{side}"].split())
        source = " ".join((documents[index]["title"] + "\n" + documents[index]["text"]).split())
        if not quote or quote not in source:
            raise StageOutputError(f"Abduction quote_{side} is not a verbatim source span")
    if data["relation"] == "Conditional":
        if not data["condition_a"].strip() or not data["condition_b"].strip():
            raise StageOutputError("Conditional attribution requires two nonempty conditions")
        if data["condition_a"].strip().casefold() == data["condition_b"].strip().casefold():
            raise StageOutputError("Conditional attribution repeated the same condition")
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


def arbitrate(attributions, weights, size, margin, query_date=None):
    active, excluded = set(range(size)), []
    as_of = date_interval(query_date) if query_date else None
    for item in attributions:
        if item["is_conflict"] and item["relation"] == "Temporal":
            older, newer = item["older"], item["newer"]
            removals = [(older, newer, "superseded")]
            if as_of:
                dates = dict(zip(item["pair"], (item["date_a"], item["date_b"])))
                old_interval, new_interval = date_interval(dates[older]), date_interval(dates[newer])
                if as_of[1] < old_interval[0]:
                    removals = [(older, newer, "future_of_query"), (newer, older, "future_of_query")]
                elif as_of[1] < new_interval[0]:
                    removals = [(newer, older, "future_of_query")]
                elif as_of[0] < new_interval[1]:
                    removals = []
            item["temporal_action"] = "retain_date_ambiguous" if not removals else [r[2] for r in removals]
            for removed, kept, reason in removals:
                active.discard(removed)
                excluded.append({"index": removed, "reason": reason, "by": kept})
    for item in attributions:
        i, j = item["pair"]
        if not item["is_conflict"] or item["relation"] != "Noise" or i not in active or j not in active:
            continue
        if abs(weights[i] - weights[j]) > margin:
            loser, winner = (i, j) if weights[i] < weights[j] else (j, i)
            active.remove(loser)
            excluded.append({"index": loser, "reason": "lower_reliability_noise", "by": winner})
    return sorted(active), excluded
