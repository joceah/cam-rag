"""Chain-of-Note, Astute RAG and FaithfulRAG inference with complete call traces."""

import time

from cam_rag.baselines import PROTOCOL_VERSION
from cam_rag.baselines.config import BaselineOutputError
from cam_rag.baselines.prompts import (
    astute_answer_prompt, astute_consolidation_prompt, astute_context, astute_internal_prompt,
    chain_of_note_prompt, consolidation_format, faithful_answer_prompt, faithful_context_prompt,
    faithful_facts_prompt, faithful_knowledge_prompt,
)
from cam_rag.structured import json_blocks, parse_structured


def output_object(text):
    """Accept one complete JSON object, optionally surrounded by prose or a fence."""
    blocks = list(json_blocks(text))
    if len(blocks) != 1 or not isinstance(blocks[0][2], dict) or text[blocks[0][1]:].strip().strip("`").strip():
        raise BaselineOutputError("Expected one complete JSON object")
    return blocks[0][2]


def validate_groups(data, documents, final=False):
    groups = data.get("groups")
    allowed = {f"Fragment {i+1}" for i in range(len(documents))} | {"Internal 1"}
    if not isinstance(groups, list):
        raise BaselineOutputError("Astute consolidation must contain a groups list")
    for group in groups:
        if (not isinstance(group, dict) or not isinstance(group.get("summary"), str)
                or not group["summary"].strip() or not isinstance(group.get("sources"), list)
                or not group["sources"] or any(not isinstance(s, str) or s not in allowed for s in group["sources"])):
            raise BaselineOutputError("Astute groups need text and valid original source labels")
        if final and (not isinstance(group.get("answer"), str)
                      or type(group.get("confidence")) not in (int, float) or not 0 <= group["confidence"] <= 1):
            raise BaselineOutputError("Astute answer groups need a candidate answer and confidence in [0, 1]")
    return groups


class PaperBaselinePipeline:
    def __init__(self, client, config, aligner=None):
        self.client, self.config, self.aligner = client, config, aligner

    def initial_request(self, example, method, documents, max_tokens):
        if method == "chain_of_note":
            return "notes_and_answer", chain_of_note_prompt(example, documents), max_tokens
        if method == "astute_rag":
            return "internal_knowledge", astute_internal_prompt(example["query"]), self.config.astute_internal_max_tokens
        if method == "faithful_rag":
            return "self_knowledge", faithful_knowledge_prompt(example["query"]), self.config.faithful_mining_max_tokens
        raise ValueError(f"Unknown paper baseline: {method}")

    def prepare(self, example, method, documents, max_tokens):
        stage, prompt, budget = self.initial_request(example, method, documents, max_tokens)
        return {"prompt": prompt, "baseline_preparation": {"protocol_version": PROTOCOL_VERSION,
                "initial_stage": stage, "max_tokens": budget,
                "remaining_stages_require_generation": method != "chain_of_note"}}

    def run(self, example, method, documents, max_tokens):
        started = time.perf_counter()
        trace = {"protocol_version": PROTOCOL_VERSION, "method": method, "calls": []}
        response = None
        prediction = None
        error = None

        def request(stage, prompt, budget):
            start = time.perf_counter()
            result = self.client.generate(prompt, budget)
            trace["calls"].append({"stage": stage, "prompt": prompt, "max_tokens": budget,
                                   "response": result, "latency_ms": 1000 * (time.perf_counter() - start)})
            if result["finish_reason"] == "length":
                raise BaselineOutputError(f"truncated at {budget} output tokens")
            return result

        try:
            response = request(*self.initial_request(example, method, documents, max_tokens))
            if method == "chain_of_note":
                data = output_object(response["text"])
                notes = data.get("notes")
                if (not isinstance(notes, list) or len(notes) != len(documents)
                        or any(not isinstance(note, dict) or note.get("fragment") != f"Fragment {i+1}"
                               or not isinstance(note.get("note"), str) or not note["note"].strip()
                               for i, note in enumerate(notes))):
                    raise BaselineOutputError("Chain-of-Note requires one reading note per original document, in order")
                trace["notes"] = notes
            elif method == "astute_rag":
                trace["internal_knowledge"] = response["text"]
                initial = astute_context(documents, response["text"])
                previous = None
                for iteration in range(1, self.config.astute_iterations):
                    response = request(f"consolidation:{iteration}",
                                       astute_consolidation_prompt(example["query"], initial, previous) + consolidation_format(),
                                       self.config.astute_consolidation_max_tokens)
                    validate_groups(output_object(response["text"]), documents)
                    previous = response["text"]
                response = request("consolidation_and_answer", astute_answer_prompt(example, initial, previous), max_tokens)
                trace["groups"] = validate_groups(output_object(response["text"]), documents, final=True)
            else:
                trace["self_knowledge"] = response["text"]
                response = request("self_context", faithful_context_prompt(example["query"], response["text"]),
                                   self.config.faithful_mining_max_tokens)
                trace["self_context"] = response["text"]
                response = request("self_facts", faithful_facts_prompt(response["text"]), self.config.faithful_mining_max_tokens)
                facts = output_object(response["text"]).get("facts")
                if not isinstance(facts, list) or any(not isinstance(f, str) or not f.strip() for f in facts):
                    raise BaselineOutputError("Self-fact extraction must return a list of nonempty strings")
                trace["self_facts"] = facts
                aligned, chunks = self.aligner.align(facts, documents)
                trace.update(aligned_chunks=aligned, context_chunks=chunks)
                response = request("self_think", faithful_answer_prompt(example, documents, aligned), max_tokens)
            prediction, operation = parse_structured(response["text"], documents, example["dataset"], method, response["finish_reason"])
            trace["response_parser"] = operation
        except BaselineOutputError as failure:
            error = f"{trace['calls'][-1]['stage']}: {failure}"
            prediction = {"answers": [], "final_answer": "", "parse_error": error}
        calls = trace["calls"]
        last = calls[-1]
        response = last["response"]
        trace["stage_error"] = error
        return {"prompt": last["prompt"], "raw_response": response["text"],
                "prediction": prediction, "baseline_trace": trace,
                "finish_reason": response["finish_reason"], "stage_requests": len(calls),
                "llm_calls": sum(c["response"]["request_count"] for c in calls),
                "truncation_retries": sum(c["response"]["request_count"] - 1 for c in calls),
                "usage": {k: sum(c["response"]["usage"].get(k, 0) for c in calls)
                          for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                "generation_attempts": response["attempts"],
                "generation_ms": 1000 * (time.perf_counter() - started)}
