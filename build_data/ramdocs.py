"""Normalize the official RAMDocs release without moving labels into evidence."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "data/raw/ramdocs/RAMDocs_test.jsonl"
    target = ROOT / "data/normalized/ramdocs/test.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    with target.open("x", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            docs = [{"id": f"R{i}D{j+1}", "title": f"Document {j+1}", "text": d["text"]}
                    for j, d in enumerate(row["documents"])]
            normalized = {
                "id": f"ramdocs:test:{i}", "dataset": "ramdocs", "subset": "default", "split": "test",
                "question": row["question"], "query": row["question"], "task": "ambiguous_with_misinformation",
                "query_context": {}, "evidence": docs, "evidence_status": "provided",
                "references": [{"answer": answer, "aliases": [], "conditions": [], "evidence_ids": []}
                               for answer in row["gold_answers"]], "reference_status": "labeled",
                "metadata": {"source_id": i, "disambig_entity": row["disambig_entity"],
                             "wrong_answers": row["wrong_answers"],
                             "document_labels": {d["id"]: {"type": raw["type"], "answer": raw["answer"]}
                                                 for d, raw in zip(docs, row["documents"])}}}
            out.write(json.dumps(normalized, ensure_ascii=False) + "\n")
    print(f"RAMDocs: {len(rows)} records -> {target}")


if __name__ == "__main__":
    main()
