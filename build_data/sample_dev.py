"""Uniformly sample a fixed development subset from one normalized benchmark file."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Input IDs must be unique")
    identity = {(r["dataset"], r["subset"], r["split"]) for r in rows}
    if len(identity) != 1 or any(r["reference_status"] != "labeled" for r in rows):
        raise ValueError("Choose one labeled native dataset split")
    indices = sorted(random.Random(args.seed).sample(range(len(rows)), args.count))
    selected = [rows[i] for i in indices]
    dataset, subset, split = next(iter(identity))
    manifest = {"dataset": dataset, "subset": subset, "native_split": split,
                "role": "development_validation_only", "input": str(args.input),
                "sampling": "uniform_without_replacement_native_input_order",
                "sampler": "sorted(random.Random(seed).sample(range(population_count), count))",
                "seed": args.seed, "population_count": len(rows), "count": args.count,
                "ids": [r["id"] for r in selected]}
    if dataset == "conditionalqa":
        def classes(items):
            return dict(Counter("answerable" if r["references"] else "unanswerable" for r in items))
        manifest.update(population_answerability=classes(rows), sampled_answerability=classes(selected))
    manifest["sampled_tasks"] = dict(Counter(r["task"] for r in selected))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "ids"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
