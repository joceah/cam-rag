"""CAM-RAG orchestration with raw per-stage responses and algorithm decisions."""

import json
import time

from jsonschema import ValidationError, validate

from cam_rag.method.abduction import abduction_schema, abduction_prompt, arbitrate, validate_attribution
from cam_rag.method.config import StageOutputError
from cam_rag.method.conflicts import discover_conflicts, reliability_weights
from cam_rag.method.generation import aggregate, leaf_prompt, route
from cam_rag.method.splitting import SplitProposal, build_tree
from cam_rag.structured import parse_structured


class CamPipeline:
    def __init__(self, retriever, nli, client, config, top_k, pool_size):
        self.retriever, self.nli, self.client, self.config = retriever, nli, client, config
        self.top_k, self.pool_size = top_k, pool_size

    def run(self, example):
        started = time.perf_counter()
        documents, vectors = self.retriever.candidate_pool(example["query"], example["evidence"], self.pool_size)
        retrieval_ms = 1000 * (time.perf_counter() - started)
        trace = {"candidate_ids": [d["id"] for d in documents], "calls": [], "branches": []}
        selected = []

        def request(stage, prompt, budget, schema):
            start = time.perf_counter()
            response = self.client.generate(prompt, budget, json_schema=schema)
            trace["calls"].append({"stage": stage, "prompt": prompt, "schema": schema,
                                   "max_tokens": budget, "response": response,
                                   "latency_ms": 1000 * (time.perf_counter() - start)})
            if response["finish_reason"] == "length":
                raise StageOutputError(f"{stage}: truncated at {budget} output tokens")
            try:
                data = json.loads(response["text"])
                validate(data, schema)
            except (json.JSONDecodeError, ValidationError) as error:
                detail = error.message if isinstance(error, ValidationError) else error.msg
                raise StageOutputError(f"{stage}: invalid structured output: {detail}") from error
            return data, response

        try:
            contra, entail, conflicts, edges = discover_conflicts(documents, vectors, self.nli, self.config)
            weights = reliability_weights(documents, contra, entail)
            trace.update(conflict_edges=edges, conflict_pairs_total=len(conflicts),
                         reliability={d["id"]: float(w) for d, w in zip(documents, weights)})
            attributions = []
            trace["attributions"] = attributions
            trace["rejected_attributions"] = []
            for pair in conflicts[:self.config.max_abduction_pairs]:
                a, b = [documents[i] for i in pair]
                data, _ = request(f"abduction:{pair[0]},{pair[1]}", abduction_prompt(example["query"], a, b),
                                  self.config.abduction_max_tokens, abduction_schema(a, b))
                try:
                    attribution = validate_attribution(data, pair, documents)
                except StageOutputError as error:
                    # An unsupported hypothesis is not a split boundary or grounds for dropping evidence.
                    trace["rejected_attributions"].append({"pair": list(pair), "proposal": data, "reason": str(error)})
                    continue
                attributions.append(attribution)
            trace["attributions"] = attributions
            active, excluded = arbitrate(attributions, weights, len(documents), self.config.noise_weight_margin,
                                         example.get("query_context", {}).get("date"))
            if documents and not active and not all(r["reason"] == "future_of_query" for r in excluded):
                raise StageOutputError("Attributions excluded all evidence; incompatible arbitration")
            trace["excluded"] = [{**r, "evidence_id": documents[r["index"]]["id"],
                                   "by_evidence_id": documents[r["by"]]["id"]} for r in excluded]
            proposals = []
            for item in attributions:
                if item["relation"] == "Conditional" and set(item["pair"]).issubset(active):
                    conditions = (item["condition_a"], item["condition_b"])
                    proposals.append(SplitProposal(tuple(item["pair"]), conditions,
                                                   self.retriever.encode_conditions(conditions)))
            tree = build_tree(active, proposals, vectors, weights, contra, self.config, documents)
            trace["tree"] = tree
            nodes, routing = route(tree, example, self.retriever.encode_conditions)
            trace["routing"] = routing
            for node in nodes:
                indices = sorted(node["indices"], key=lambda i: -documents[i]["retrieval_score"])[:self.top_k]
                docs = [documents[i] for i in indices]
                for d in docs:
                    if d["id"] not in {s["id"] for s in selected}:
                        selected.append(d)
                prompt, schema = leaf_prompt(example, docs, node["conditions"])
                _, response = request("leaf_generation:" + node["id"], prompt,
                                      self.config.generation_max_tokens, schema)
                prediction, _ = parse_structured(response["text"], docs, example["dataset"], "flat", response["finish_reason"])
                if prediction["parse_error"]:
                    raise StageOutputError(f"Leaf {node['id']}: {prediction['parse_error']}")
                for answer in prediction["answers"]:
                    answer["conditions"] = list(node["conditions"])
                trace["branches"].append({"node_id": node["id"], "conditions": node["conditions"],
                                          "evidence_ids": [d["id"] for d in docs], "prediction": prediction})
            prediction = aggregate(trace["branches"], example)
            trace["status"] = "complete"
        except StageOutputError as error:
            trace.update(status="model_output_error", error=str(error))
            prediction = {"answers": [], "final_answer": "", "parse_error": str(error)}
        usage = {key: sum(c["response"]["usage"].get(key, 0) for c in trace["calls"])
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        trace["total_ms"] = 1000 * (time.perf_counter() - started)
        trace["llm_calls"] = len(trace["calls"])
        return {"evidence_ids": [d["id"] for d in selected],
                "retrieval_scores": [d["retrieval_score"] for d in selected], "retrieval_ms": retrieval_ms,
                "prompt": "\n\n".join(c["prompt"] for c in trace["calls"]),
                "raw_response": json.dumps([{"stage": c["stage"], "text": c["response"]["text"]} for c in trace["calls"]], ensure_ascii=False),
                "usage": usage, "finish_reason": "length" if any(c["response"]["finish_reason"] == "length" for c in trace["calls"]) else "stop",
                "generation_ms": sum(c["latency_ms"] for c in trace["calls"]), "prediction": prediction,
                "cam_trace": trace}
