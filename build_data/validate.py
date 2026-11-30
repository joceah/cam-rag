"""Check the shared data format and summarize the real benchmark records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary, seen = {}, set()
    for path in sorted((ROOT / "data/normalized").rglob("*.jsonl")):
        stats = {"records": 0, "withheld": 0, "missing_evidence": 0, "empty_context": 0,
                 "evidence_blocks": 0, "reference_branches": 0,
                 "unresolved_citations": 0, "unanswerable": 0}
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                assert row["id"] not in seen, f"Duplicate id: {row['id']}"
                seen.add(row["id"])
                assert row["question"].strip() and row["query"].strip(), row["id"]
                ids = [d["id"] for d in row["evidence"]]
                assert len(ids) == len(set(ids)), row["id"]
                assert all(d["text"].strip() for d in row["evidence"]), row["id"]
                assert bool(ids) == (row["evidence_status"] == "provided"), row["id"]
                assert (row["references"] is None) == (row["reference_status"] == "withheld"), row["id"]
                for ref in row["references"] or []:
                    assert isinstance(ref["answer"], str) and ref["answer"].strip(), row["id"]
                    assert set(ref["evidence_ids"]) <= set(ids), row["id"]
                    assert set(ref.get("condition_evidence_ids", [])) <= set(ids), row["id"]
                    stats["unresolved_citations"] += len(ref.get("unresolved_citations", []))
                stats["records"] += 1
                stats["withheld"] += row["reference_status"] == "withheld"
                stats["missing_evidence"] += row["evidence_status"] == "missing"
                stats["empty_context"] += row["evidence_status"] == "empty_context"
                stats["evidence_blocks"] += len(ids)
                stats["reference_branches"] += len(row["references"] or [])
                stats["unanswerable"] += row["references"] == [] or row["task"] == "unanswerable"
        key = path.relative_to(ROOT / "data/normalized").as_posix()
        summary[key] = stats
        print(f"{key}: {stats}")
    if not summary:
        raise SystemExit("No normalized data. Run python -m build_data.normalize first.")
    out = ROOT / "data/stats.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(seen):,} records; wrote data/stats.json")


if __name__ == "__main__":
    main()
