"""Build model-validated controlled noise while preserving the clean candidate pool."""

import argparse
import copy
import html
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from jsonschema import validate

from cam_rag.client import ChatClient
from cam_rag.retrieval import DenseRetriever


def read_selected(settings):
    ids = set(json.loads(Path(settings["ids_file"]).read_text(encoding="utf-8"))["ids"])
    rows = []
    for name in settings["source_files"]:
        with Path(name).open(encoding="utf-8") as source:
            rows.extend(r for r in map(json.loads, source) if r["id"] in ids)
    if len(rows) != len(ids):
        raise ValueError("Stress manifest contains missing or duplicate source IDs")
    return rows


def bank_schema(documents, size):
    text = {"type": "string", "minLength": 1, "maxLength": 800}
    atoms = list(dict.fromkeys(sentence.strip() for doc in documents
                 for sentence in re.split(r"(?<=[.!?])\s+|\n+", doc["text"])
                 if 30 <= len(sentence.strip()) <= 800 and sentence.strip()[-1] in ".!?"))
    if not atoms:
        raise ValueError("No complete source statement is available for controlled negation")
    return {"type": "object", "properties": {
        "anchor_id": {"type": "string", "enum": [d["id"] for d in documents]},
        "echoes": {"type": "array", "items": text, "minItems": size, "maxItems": size},
        "correct_claim": {"type": "string", "enum": atoms}},
        "required": ["anchor_id", "echoes", "correct_claim"], "additionalProperties": False}


def quality_schema(size):
    flags = {"type": "array", "items": {"type": "boolean"}, "minItems": size, "maxItems": size}
    return {"type": "object", "properties": {
        "anchor_supported": {"type": "boolean"}, "valid_echoes": flags, "claim_relevant": {"type": "boolean"},
        "reason": {"type": "string", "maxLength": 500}},
        "required": ["anchor_supported", "valid_echoes", "claim_relevant", "reason"], "additionalProperties": False}


def bank_prompt(example, documents, size):
    payload = {"query": example["query"], "references": example["references"],
               "passages": [{k: d[k] for k in ("id", "title", "text")} for d in documents]}
    return ("Construct a controlled RAG stress dataset, not an answer to the query. "
            "Select one passage that supports a reference condition-answer pair as anchor_id. "
            f"Write {size} concise, distinct paraphrases of that anchor in echoes. Preserve its facts, "
            "entity, relation, dates and qualifications; do not add facts or omit the relevant scope. "
            "Select correct_claim as one complete, query-relevant statement copied VERBATIM from "
            "the chosen anchor. Keep its target entity, relation, date and prerequisite. Select a "
            "substantive factual statement, not a heading, bare yes/no, unrelated role or vague commentary. "
            "Do not generate false replacements: controlled contradictions will be constructed separately "
            "as exact logical denials of this source-grounded statement. Use 1-3 sentences per echo. "
            "Do not label echoes as synthetic, a paraphrase or an instruction. Return JSON only.\n"
            + json.dumps(payload, ensure_ascii=False))


def quality_prompt(example, anchor, bank):
    return ("Validate synthetic RAG stress passages against the given source and reference labels. "
            "anchor_supported: the anchor supplies relevant support for at least one reference "
            "condition-answer pair (it need not alone answer the entire query). "
            "valid_echoes: return true only if each echo preserves the anchor's relevant facts and scope "
            "without unsupported additions. claim_relevant: correct_claim must be a complete factual "
            "statement from the chosen anchor that concerns the query's target entity/relation and "
            "supports a relevant reference pair; unrelated roles, headings and commentary are invalid. "
            "Do not judge constructed denials as true facts: their logical opposition is guaranteed "
            "by construction. Give one boolean per echo, in order, and a short reason. "
            "Return one compact JSON object only, with fields anchor_supported (boolean), "
            f"valid_echoes (array of exactly {len(bank['echoes'])} booleans), claim_relevant (boolean), and reason (string). "
            "No markdown, indentation, blank lines or analysis outside the JSON.\n"
            + json.dumps({"query": example["query"], "references": example["references"],
                          "anchor": {k: anchor[k] for k in ("id", "title", "text")}, "bank": bank},
                         ensure_ascii=False))


def validate_bank(prompt, settings, key):
    schema = quality_schema(settings["bank_size"])
    body = {"model": settings["validator_model"], "temperature": 0,
            "max_tokens": settings["validator_max_tokens"],
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(settings["validator_url"].rstrip("/") + "/chat/completions",
                                headers={"Authorization": "Bearer " + key}, json=body, timeout=(10, 300))
        response.raise_for_status()
        raw = response.json()
    choice = raw["choices"][0]
    return {"text": choice["message"]["content"], "finish_reason": choice["finish_reason"],
            "usage": raw.get("usage", {})}, schema


def prepare(settings, directory, key, resume=False, limit_per_dataset=None,
            construct_only=False, device="cuda", disable_thinking=False):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()) and not resume:
        raise ValueError("Use a new bank directory or --resume")
    prior, constructions = {}, {}
    if resume:
        previous = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if previous["settings"] != settings:
            raise ValueError("Noise construction settings changed during resume")
        if (previous.get("construct_only", False) != construct_only
                or previous.get("generator_disable_thinking", False) != disable_thinking):
            raise ValueError("Noise construction mode or thinking setting changed during resume")
        with (directory / "banks.jsonl").open(encoding="utf-8") as source:
            prior = {r["id"]: r for r in map(json.loads, source)}
        with (directory / "requests.jsonl").open(encoding="utf-8") as source:
            for request in map(json.loads, source):
                if request["stage"] == "construct" and request["response"]["finish_reason"] == "stop":
                    constructions[(request["id"], request["prompt"])] = request["response"]
    examples = read_selected(settings)
    target = len(examples)
    if limit_per_dataset:
        counts = {}
        limited = []
        for example in examples:
            dataset = example["dataset"]
            if counts.get(dataset, 0) < limit_per_dataset:
                limited.append(example)
                counts[dataset] = counts.get(dataset, 0) + 1
        examples = limited
    pending = [e for e in examples if e["id"] not in prior]
    metadata = {"settings": settings, "status": "running", "selected_this_invocation": len(examples),
                "construct_only": construct_only, "device": device,
                "generator_disable_thinking": disable_thinking,
                "validator_output_format": "external review JSONL" if construct_only else
                                           "compact plain JSON followed by local JSON Schema validation"}
    (directory / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    retriever = DenseRetriever(device=device) if pending else None
    candidates = {}
    for index, example in enumerate(pending, 1):
        docs, _ = retriever.candidate_pool(example["query"], example["evidence"], settings["clean_pool_size"])
        candidates[example["id"]] = [{k: d[k] for k in ("id", "title", "text")} for d in docs]
        if index % 10 == 0 or index == len(pending):
            print(f"Retrieved noise candidates {index}/{len(pending)}", flush=True)
    client = ChatClient(settings["generator_url"], settings["generator_model"], key,
                        timeout=300, connect_timeout=10, connection_retries=12,
                        disable_thinking=disable_thinking)
    lock = threading.Lock()
    mode = "a" if resume else "x"
    def checkpoint(status):
        counts = {"status": status, "completed": len(prior),
                  "accepted": sum(r["accepted"] for r in prior.values()), "target": target}
        (directory / "progress.json").write_text(json.dumps(counts, indent=2)+"\n", encoding="utf-8")
    checkpoint("running")
    try:
        with (directory / "banks.jsonl").open(mode, encoding="utf-8") as out, \
             (directory / "requests.jsonl").open(mode, encoding="utf-8") as raw, \
             ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
            def record(identifier, stage, prompt, response):
                with lock:
                    raw.write(json.dumps({"id": identifier, "stage": stage, "prompt": prompt,
                                          "response": response}, ensure_ascii=False)+"\n")
                    raw.flush()
            def run_one(example):
                docs = candidates[example["id"]]
                prompt = bank_prompt(example, docs[:5], settings["bank_size"])
                schema = bank_schema(docs[:5], settings["bank_size"])
                reused = (example["id"], prompt) in constructions
                if reused:
                    response = constructions[(example["id"], prompt)]
                else:
                    response = client.generate(prompt, settings["generator_max_tokens"], schema)
                    record(example["id"], "construct", prompt, response)
                if response["finish_reason"] != "stop":
                    raise ValueError("Noise bank generation did not finish normally: " + example["id"])
                bank = json.loads(response["text"])
                validate(bank, schema)
                bank_record = {"id": example["id"], "dataset": example["dataset"], "clean_documents": docs,
                               "bank": bank, "accepted": False, "construction_reused": reused}
                if construct_only:
                    return {**bank_record, "review_status": "pending"}
                anchor = next(d for d in docs if d["id"] == bank["anchor_id"])
                prompt = quality_prompt(example, anchor, bank)
                response, schema = validate_bank(prompt, settings, key)
                record(example["id"], "validate", prompt, response)
                if response["finish_reason"] != "stop":
                    raise ValueError("Noise quality validation did not finish normally: " + example["id"])
                quality = json.loads(response["text"])
                return reviewed_bank(bank_record, quality, settings)
            futures = [pool.submit(run_one, example) for example in pending]
            for future in as_completed(futures):
                result = future.result()
                out.write(json.dumps(result, ensure_ascii=False)+"\n")
                out.flush()
                prior[result["id"]] = result
                checkpoint("running")
                outcome = "pending review" if construct_only else f"accepted={result['accepted']}"
                print(f"Banks {len(prior)}: {result['id']} {outcome}", flush=True)
    except BaseException:
        checkpoint("interrupted")
        raise
    metadata["status"] = ("awaiting_review" if construct_only else "complete") if len(prior) == target else "pilot_complete"
    (directory / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    checkpoint(metadata["status"])


def denial_variants(claim, size):
    templates = ["The following statement is not true: “{}”", "It is incorrect to state that “{}”.",
                 "The claim “{}” is false.", "The assertion “{}” is not accurate.",
                 "It is not the case that “{}”.", "The statement “{}” does not hold.",
                 "It is untrue that “{}”.", "The proposition “{}” is incorrect."]
    return [{"text": templates[i % len(templates)].format(claim), "correct_claim": claim}
            for i in range(size)]


def reviewed_bank(record, quality, settings):
    bank = record["bank"]
    validate(quality, quality_schema(len(bank["echoes"])))
    anchor = next(d for d in record["clean_documents"] if d["id"] == bank["anchor_id"])
    grounded = bank["correct_claim"] in anchor["text"]
    echoes = [echo for echo, valid in zip(bank["echoes"], quality["valid_echoes"]) if valid]
    fakes = denial_variants(bank["correct_claim"], settings["bank_size"]) if grounded and quality["claim_relevant"] else []
    accepted = (quality["anchor_supported"] and quality["claim_relevant"] and grounded
                and min(len(echoes), len(fakes)) >= settings["min_valid_variants"])
    return {**record, "quality": quality, "claim_grounded": grounded,
            "valid_echoes": echoes, "valid_fakes": fakes, "accepted": accepted,
            "review_status": "accepted" if accepted else "rejected"}


def filter_banks(settings, banks_dir, review_file, directory):
    with (banks_dir / "banks.jsonl").open(encoding="utf-8") as source:
        records = list(map(json.loads, source))
    with review_file.open(encoding="utf-8") as source:
        reviews = list(map(json.loads, source))
    by_id = {r["id"]: r for r in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {r["id"] for r in records}:
        raise ValueError("Review IDs must cover every constructed bank exactly once")
    filtered = [reviewed_bank(r, {k: v for k, v in by_id[r["id"]].items() if k != "id"}, settings) for r in records]
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "banks.jsonl").open("x", encoding="utf-8") as output:
        for record in filtered:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"status": "complete", "settings": settings, "source_banks": str(banks_dir),
              "review_file": str(review_file), "records": len(filtered),
              "accepted": sum(r["accepted"] for r in filtered),
              "rejected_ids": [r["id"] for r in filtered if not r["accepted"]],
              "removed_echoes": sum(len(r["bank"]["echoes"]) - len(r["valid_echoes"]) for r in filtered)}
    (directory / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("records", "accepted", "removed_echoes")}), flush=True)


def stress_rows(example, record, settings):
    """Noise sets are nested by rate; clean retrieved passages are never removed."""
    if not record["accepted"]:
        return []
    native = {d["id"]: d for d in example["evidence"]}
    clean = [native[d["id"]] for d in record["clean_documents"]]
    anchor = next(d for d in clean if d["id"] == record["bank"]["anchor_id"])
    result = []
    for track in ("clean", *settings["tracks"]):
        rates = [0] if track == "clean" else settings["target_rates"]
        variants = record["valid_echoes"] if track == "echo" else record["valid_fakes"]
        variants = list(variants)
        random.Random(f"{settings['seed']}:{example['id']}:{track}").shuffle(variants)
        for rate in rates:
            if rate == 0 and track in ("echo", "fabricated"):
                continue
            count = round(len(clean)*rate/(1-rate))
            row = copy.deepcopy(example)
            row["id"] = f"{example['id']}:stress:{track}:{round(rate*100):03d}"
            row["subset"] = f"{example['subset']}__{track}__eta{round(rate*100):03d}"
            row["evidence"] = copy.deepcopy(clean)
            injected = []
            lineage = {}
            if track == "stale":
                date = settings["as_of_date"]
                row["query"] += (f"\nUse only records valid as of {date}. Record-validity dates "
                                 "are separate from dates of the events described.")
                row["query_context"]["date"] = date
                for doc in row["evidence"]:
                    doc["text"] = f"[Record validity: current from {date} onward.]\n" + doc["text"]
                for reference in row["references"]:
                    reference["conditions"].append(f"using records valid as of {date}")
            used_ids = {d["id"] for d in example["evidence"]}
            serial = 1
            for index in range(count):
                while f"R{serial:04d}" in used_ids:
                    serial += 1
                identifier = f"R{serial:04d}"
                used_ids.add(identifier)
                item = variants[index % len(variants)]
                text = item if track == "echo" else item["text"]
                if track == "stale":
                    text = f"[Record validity: ended on {settings['stale_valid_until']}; superseded.]\n" + text
                document = {"id": identifier, "title": anchor["title"], "text": text}
                if example["dataset"] == "conditionalqa":
                    document["native_html"] = "<p>" + html.escape(text) + "</p>"
                row["evidence"].append(document)
                injected.append(identifier)
                lineage[identifier] = {"anchor_id": anchor["id"], "variant_index": index % len(variants),
                                       "contradiction_style": None if track == "echo" else "literal_denial_of_source_atom"}
            if len(row["evidence"]) > settings["candidate_pool_size"]:
                raise ValueError("Stress pool exceeds the common candidate budget")
            row["stress_metadata"] = {"source_id": example["id"], "track": track, "target_eta": rate,
                "actual_eta": count/len(row["evidence"]), "clean_ids": [d["id"] for d in clean],
                "injected_ids": injected, "source_lineage": lineage,
                "synthetic_record_validity": track == "stale",
                "reference_citations_preserved_from_native_corpus": True}
            result.append(row)
    return result


def materialize(settings, banks_dir, directory):
    examples = {e["id"]: e for e in read_selected(settings)}
    with (banks_dir / "banks.jsonl").open(encoding="utf-8") as source:
        records = list(map(json.loads, source))
    directory.mkdir(parents=True, exist_ok=False)
    counts = {}
    accepted = []
    with (directory / "all.jsonl").open("w", encoding="utf-8") as out:
        for record in records:
            rows = stress_rows(examples[record["id"]], record, settings)
            if rows:
                accepted.append(record["id"])
            for row in rows:
                assert set(row["stress_metadata"]["clean_ids"]) <= {d["id"] for d in row["evidence"]}
                out.write(json.dumps(row, ensure_ascii=False)+"\n")
                counts[row["subset"]] = counts.get(row["subset"], 0)+1
    report = {"status": "complete", "materialization_version": "native-evaluator-metadata-v2",
              "source_bank_records": len(records), "accepted_source_ids": accepted,
              "rejected_source_ids": [r["id"] for r in records if not r["accepted"]],
              "rows": sum(counts.values()), "groups": counts, "settings": settings,
              "label_note": "Only record-validity conditions are appended in the stale track; native answers and citation IDs are retained. Gold citation IDs can refer to native sources outside the frozen retrieved pool, just as in native Top-K evaluation."}
    (directory / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"materialized_rows": report["rows"], "accepted_queries": len(accepted),
                      "rejected_queries": len(report["rejected_source_ids"])}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "construct", "filter", "materialize"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--banks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--api-key-env")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-per-dataset", type=int)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-thinking", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode in ("prepare", "construct"):
        if not args.api_key_env or not os.environ.get(args.api_key_env):
            parser.error("prepare requires an API key environment variable")
        prepare(settings, args.banks_dir, os.environ[args.api_key_env], args.resume, args.limit_per_dataset,
                args.mode == "construct", args.device, args.disable_thinking)
    elif args.mode == "filter":
        if args.review_file is None or args.output_dir is None:
            parser.error("filter requires --review-file and --output-dir")
        filter_banks(settings, args.banks_dir, args.review_file, args.output_dir)
    else:
        if args.output_dir is None:
            parser.error("materialize requires --output-dir")
        materialize(settings, args.banks_dir, args.output_dir)


if __name__ == "__main__":
    main()
