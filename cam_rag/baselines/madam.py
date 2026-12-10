"""Transport adapter for the unmodified official RAMDocs MADAM implementation."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_official():
    path = ROOT / "data/raw/ramdocs/run_madam_rag.py"
    spec = importlib.util.spec_from_file_location("ramdocs_official_madam", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_aggregation(text):
    marker = "All Correct Answers:"
    if marker not in text:
        return {"answers": [], "final_answer": "", "parse_error": "Missing All Correct Answers marker"}
    tail = text.split(marker, 1)[1].lstrip()
    try:
        answers, _ = json.JSONDecoder().raw_decode(tail)
    except json.JSONDecodeError as error:
        return {"answers": [], "final_answer": "", "parse_error": str(error)}
    if not isinstance(answers, list) or any(not isinstance(a, str) for a in answers):
        return {"answers": [], "final_answer": "", "parse_error": "Expected a JSON string list"}
    return {"answers": [{"answer": a, "conditions": [], "evidence_ids": [], "condition_evidence_ids": []}
                        for a in answers], "final_answer": answers[0] if len(answers) == 1 else "", "parse_error": None}


def run_madam(official, example, client):
    # The official generator uses a single user message, deterministic decoding,
    # 128 output tokens, three rounds, and its original early-stop criterion.
    def generator(messages, max_new_tokens, top_p, do_sample):
        response = client.generate(messages[0]["content"], max_new_tokens)
        return [{"generated_text": [*messages, {"role": "assistant", "content": response["text"]}]}]

    records = official.multi_agent_debate(example["query"], [d["text"] for d in example["evidence"]],
                                          generator, num_rounds=3)
    text = records["final_aggregation"] or ""
    return {"prediction": parse_aggregation(text), "raw_response": text, "madam_trace": records,
            "evidence_ids": [d["id"] for d in example["evidence"]]}
