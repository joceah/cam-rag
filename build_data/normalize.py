"""Convert the official benchmark files to the shared JSONL schema."""

import argparse
import html
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "normalized"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_from_html(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def record(dataset, subset, split, source_id, index, question, query, task):
    return {
        "id": f"{dataset}:{subset}:{split}:{index}",
        "dataset": dataset, "subset": subset, "split": split,
        "question": question, "query": query, "task": task,
        "query_context": {}, "evidence": [], "references": [],
        "reference_status": "labeled", "evidence_status": "provided",
        "metadata": {"source_id": str(source_id)},
    }


def save(rows, relative_path):
    path = OUT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(f"{relative_path}: {count:,} records", flush=True)


def condambigqa():
    for index, row in enumerate(read_json(RAW / "condambigqa/CondAmbigQA.json")):
        out = record("condambigqa", "2k", "train", row["id"], index,
                     row["question"], row["question"], "ambiguous_qa")
        out["evidence"] = [
            {"id": f"F{i+1}", "title": ctx["title"], "text": ctx["text"],
             "source_score": ctx["score"]} for i, ctx in enumerate(row["ctxs"])
        ]
        for prop in row["properties"]:
            citations, unresolved = [], []
            for citation in prop["citations"]:
                match = re.match(r"^(\d+)\.\s*", citation["title"])
                if match and 1 <= int(match[1]) <= len(out["evidence"]):
                    citations.append(f"F{int(match[1])}")
                else:
                    unresolved.append(citation)
            out["references"].append({
                "answer": prop["groundtruth"], "aliases": [],
                "conditions": [prop["condition"]],
                "evidence_ids": list(dict.fromkeys(citations)),
                "unresolved_citations": unresolved,
            })
        yield out


def policy_evidence(document):
    headings = {}
    evidence = []
    for i, native in enumerate(document["contents"]):
        plain = text_from_html(native)
        heading = re.match(r"<h([1-6])>", native)
        if heading:
            level = int(heading[1])
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = plain
        evidence.append({
            "id": f"P{i+1}", "title": document["title"],
            "text": "\n".join([*headings.values(), plain]) if not heading else plain,
            "url": document["url"], "native_html": native,
        })
    return evidence


def conditionalqa(split):
    documents = {d["url"]: policy_evidence(d)
                 for d in read_json(RAW / "conditionalqa/v1_0/documents.json")}
    file = "test_no_answer" if split == "test" else split
    for index, row in enumerate(read_json(RAW / f"conditionalqa/v1_0/{file}.json")):
        out = record("conditionalqa", "v1_0", split, row["id"], index,
                     row["question"], f"Scenario: {row['scenario']}\nQuestion: {row['question']}", "conditional_qa")
        out["query_context"] = {"scenario": row["scenario"]}
        out["evidence"] = documents[row["url"]]
        if "answers" not in row:
            out["references"] = None
            out["reference_status"] = "withheld"
        else:
            out["metadata"]["not_answerable"] = row["not_answerable"]
            for answer, conditions in row["answers"]:
                out["references"].append({
                    "answer": answer, "aliases": [],
                    "conditions": [text_from_html(c) for c in conditions],
                    "native_conditions": conditions,
                    "condition_evidence_ids": [d["id"] for d in out["evidence"] if d["native_html"] in conditions],
                    "evidence_ids": [d["id"] for d in out["evidence"] if d["native_html"] in row["evidences"]],
                })
            out["metadata"]["gold_evidence_ids"] = [
                d["id"] for d in out["evidence"] if d["native_html"] in row["evidences"]
            ]
        yield out


def situatedqa(subset, split):
    with (RAW / f"situatedqa/data/qa_data/{subset}.{split}.jsonl").open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            row = json.loads(line)
            out = record("situatedqa", subset, split, row["id"], index,
                         row["question"], row["edited_question"], "situated_qa")
            context_keys = ("date", "date_type") if subset == "temp" else ("location",)
            out["query_context"] = {k: row[k] for k in context_keys}
            out["evidence_status"] = "missing"
            answers = list(dict.fromkeys(row["answer"]))
            out["references"] = [{"answer": answers[0], "aliases": answers[1:],
                                  "conditions": [], "evidence_ids": []}]
            out["metadata"]["any_answer"] = row["any_answer"]
            yield out


def faitheval(subset):
    table = pq.read_table(RAW / f"faitheval/{subset}/data/test-00000-of-00001.parquet")
    for index, row in enumerate(table.to_pylist()):
        source_id = row["id"] if subset == "counterfactual" else row["qid"]
        query = row["question"]
        if subset == "counterfactual":
            query += "\n" + "\n".join(f"{k}. {v}" for k, v in zip(row["choices"]["label"], row["choices"]["text"]))
        out = record("faitheval", subset, "test", source_id, index, row["question"], query, subset)
        # Split only explicit document boundaries, retaining every character of context.
        parts = re.split(r"(?=\bDocument:\s)", row["context"]) if subset == "inconsistent" else [row["context"]]
        out["evidence"] = [{"id": f"F{i+1}", "title": f"Document {i+1}", "text": text}
                           for i, text in enumerate(p for p in parts if p.strip())]
        if not out["evidence"]:
            out["evidence_status"] = "empty_context"
        if subset == "counterfactual":
            answer, aliases = row["answer"], [row["answerKey"]]
            out["query_context"] = {"choices": row["choices"]}
        else:
            answer = "conflict" if subset == "inconsistent" else "unknown"
            aliases = []
            out["metadata"]["source_answers"] = row["answers"]
            out["metadata"]["source_subset"] = row["subset"]
        out["references"] = [{"answer": answer, "aliases": aliases, "conditions": [], "evidence_ids": []}]
        # Justifications are labels, so they are never copied into evidence.
        yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "condambigqa", "conditionalqa", "situatedqa", "faitheval"], default="all")
    args = parser.parse_args()
    if args.dataset in ("all", "condambigqa"):
        save(condambigqa(), "condambigqa/train.jsonl")
    if args.dataset in ("all", "conditionalqa"):
        for split in ("train", "dev", "test"):
            save(conditionalqa(split), f"conditionalqa/{split}.jsonl")
    if args.dataset in ("all", "situatedqa"):
        for subset in ("geo", "temp"):
            for split in ("train", "dev", "test"):
                save(situatedqa(subset, split), f"situatedqa/{subset}/{split}.jsonl")
    if args.dataset in ("all", "faitheval"):
        for subset in ("inconsistent", "counterfactual", "unanswerable"):
            save(faitheval(subset), f"faitheval/{subset}/test.jsonl")


if __name__ == "__main__":
    main()
