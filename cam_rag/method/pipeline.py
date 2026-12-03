"""CAM-RAG V2 orchestration with grounded claims, cluster abduction and MDL traces."""

import json
import threading
import time
from itertools import combinations

from jsonschema import ValidationError, validate

from cam_rag.client import TRUNCATION_RETRY_POLICY
from cam_rag.method.abduction import (JOINT_ABDUCTION_SCHEMA, joint_abduction_prompt,
                                      arbitrate, validate_joint_abduction)
from cam_rag.method.claims import claim_prompt, claim_schema, materialize_claims
from cam_rag.method.config import StageOutputError
from cam_rag.method.conflicts import cluster_claims, smoothed_weights
from cam_rag.method.generation import NATIVE_TASK_DATASETS, route, strict_degeneration, tree_prompt
from cam_rag.method.splitting import SplitProposal, build_tree, leaves
from cam_rag.structured import first_json_object, parse_structured


class CamPipeline:
    def __init__(self, retriever, client, config, top_k, pool_size):
        self.retriever, self.client, self.config = retriever, client, config
        self.top_k, self.pool_size = top_k, pool_size
        self.local_inference_lock = threading.Lock()

    def encode_texts(self, texts):
        with self.local_inference_lock:
            return self.retriever.encode_texts(texts)

    def run(self, example, replay=None):
        if replay is not None and replay.get("method_version") != "v2":
            raise ValueError("CAM-RAG V2 replay requires a V2 trace")
        if replay is not None and replay.get("client_retry_policy") != TRUNCATION_RETRY_POLICY:
            raise ValueError("Replay requires the same truncated-response retry policy")
        started = time.perf_counter()
        with self.local_inference_lock:
            retrieval_start = time.perf_counter()
            documents, _ = self.retriever.candidate_pool(example["query"], example["evidence"], self.pool_size)
            retrieval_ms = 1000 * (time.perf_counter() - retrieval_start)
        trace = {"method_version": "v2", "client_retry_policy": TRUNCATION_RETRY_POLICY,
                 "candidate_ids": [d["id"] for d in documents],
                 "calls": [], "branches": [], "rejected_claims": []}
        selected = []

        def request_key(stage, prompt, budget, schema, validation_schema):
            return stage, prompt, budget, json.dumps([schema, validation_schema], sort_keys=True)

        recorded = {request_key(c["stage"], c["prompt"], c["max_tokens"], c["schema"], c["validation_schema"]): c
                    for c in (replay or {}).get("calls", []) if c["response"]["finish_reason"] == "stop"}

        def request(stage, prompt, budget, schema=None, validation_schema=None):
            start = time.perf_counter()
            validation_schema = validation_schema if validation_schema is not None else schema
            key = request_key(stage, prompt, budget, schema, validation_schema)
            reused = key in recorded
            response = recorded[key]["response"] if reused else self.client.generate(prompt, budget, json_schema=schema)
            trace["calls"].append({"stage": stage, "prompt": prompt, "schema": schema,
                                   "validation_schema": validation_schema, "max_tokens": budget,
                                   "response": response, "reused": reused,
                                   "latency_ms": 1000 * (time.perf_counter() - start)})
            if validation_schema is None:
                return None, response
            if response["finish_reason"] == "length":
                raise StageOutputError(f"{stage}: truncated at {budget} output tokens")
            try:
                data = first_json_object(response["text"])
                validate(data, validation_schema)
            except ValidationError as error:
                raise StageOutputError(f"{stage}: invalid structured output: {error.message}") from error
            return data, response

        try:
            claims = []
            for start in range(0, len(documents), self.config.claim_batch_size):
                batch = documents[start:start + self.config.claim_batch_size]
                data, _ = request(f"answer_extraction:{start}", claim_prompt(example["query"], batch),
                                  self.config.claim_max_tokens, claim_schema(batch, self.config.claim_max_answers))
                accepted, rejected = materialize_claims(data, batch, len(claims))
                claims.extend(accepted)
                trace["rejected_claims"].extend(rejected)
            trace["claims"] = claims
            answer_vectors = self.encode_texts([c["answer"] for c in claims]) if len(claims) > 1 else None
            clusters, labels = cluster_claims(claims, answer_vectors, self.config.cluster_sim_threshold)
            weights = smoothed_weights(claims, clusters)
            representatives = [max(indices, key=lambda i: weights[i]) for indices in clusters]
            trace["answer_clusters"] = [
                {"id": f"Y{y+1}", "claim_ids": [claims[i]["id"] for i in indices],
                 "representative_id": claims[representatives[y]]["id"],
                 "answer": claims[representatives[y]]["answer"], "weight": float(weights[indices].sum())}
                for y, indices in enumerate(clusters)]
            conflicts = list(combinations(range(len(clusters)), 2))
            cluster_weights = [cluster["weight"] for cluster in trace["answer_clusters"]]
            ranked = sorted(range(len(clusters)), key=lambda y: -cluster_weights[y])
            selected_clusters = [{"cluster_id": f"Y{y+1}", "claim_index": representatives[y],
                                  "weight": cluster_weights[y]}
                                 for y in ranked[:self.config.abduction_top_clusters]]
            trace["abduction_cluster_ids"] = [v["cluster_id"] for v in selected_clusters]
            trace.update(conflict_pairs_total=len(conflicts),
                         discovery="complete-link-answer-clusters-with-numeric-polarity-guards-v2",
                         reliability={c["id"]: float(w) for c, w in zip(claims, weights)},
                         abduction_skipped=len(clusters) <= 1, rejected_attributions=[])
            attributions = []
            trace["attributions"] = attributions
            if len(selected_clusters) > 1:
                data = None
                try:
                    data, _ = request("joint_abduction", joint_abduction_prompt(example["query"], selected_clusters, claims),
                                      self.config.abduction_max_tokens, validation_schema=JOINT_ABDUCTION_SCHEMA)
                except StageOutputError as error:
                    trace["rejected_attributions"].append({"kind": "joint_output", "proposal": data, "reason": str(error)})
                else:
                    accepted, rejected = validate_joint_abduction(data, selected_clusters, claims)
                    attributions.extend(accepted)
                    trace["rejected_attributions"].extend(rejected)
            active, excluded = arbitrate(attributions, weights, clusters, self.config.noise_weight_margin,
                                         claims, example.get("query_context", {}).get("date"))
            trace["excluded"] = [{**r, "claim_id": claims[r["index"]]["id"],
                                   "evidence_id": claims[r["index"]]["source_id"],
                                   "by_evidence_id": claims[r["by"]]["source_id"]} for r in excluded]
            trace["unresolved_noise"] = [item["cluster_pair"] for item in attributions
                                         if item["is_conflict"] and item["relation"] == "Noise"
                                         and all(any(i in active for i in clusters[labels[p]]) for p in item["pair"])]
            proposals = []
            for item in attributions:
                if item["relation"] == "Conditional" and set(item["pair"]).issubset(active):
                    conditions = (item["condition_a"], item["condition_b"])
                    proposals.append(SplitProposal(tuple(item["pair"]), conditions, self.encode_texts(conditions)))
            # Condition membership uses the grounded support span, not the entire passage or a model paraphrase.
            claim_vectors = self.encode_texts([c["quote"] for c in claims]) if proposals else None
            tree = build_tree(active, proposals, claim_vectors, weights, labels, self.config, claims)
            trace["tree"] = tree
            nodes, trace["routing"] = route(tree, example, self.encode_texts)
            tree_leaves = leaves(tree)
            degenerate = strict_degeneration(tree_leaves)
            trace.update(generation_mode="single_call", tree_leaf_count=len(tree_leaves),
                         strict_degeneration=degenerate, arbitration_applied_to_generation=not degenerate)
            if degenerate:
                # V2's strict no-split protocol restores the original dense Top-K even after arbitration.
                selected = documents[:self.top_k]
                trace["branches"] = [{"node_id": "root", "conditions": [],
                                      "evidence_ids": [d["id"] for d in selected]}]
            else:
                selected_ids = set()
                for node in nodes:
                    source_ids = set(node["evidence_ids"])
                    docs = [d for d in documents if d["id"] in source_ids]
                    chosen_ids = {d["id"] for d in docs}
                    selected_ids.update(chosen_ids)
                    trace["branches"].append({"node_id": node["id"], "conditions": node["conditions"],
                                              "evidence_ids": [d["id"] for d in docs],
                                              "claims": [{"claim_id": claims[i]["id"],
                                                          "source_id": claims[i]["source_id"],
                                                          "quote": claims[i]["quote"]} for i in node["indices"]
                                                         if claims[i]["source_id"] in chosen_ids]})
                fully_excluded = {c["source_id"] for c in claims} - {claims[i]["source_id"] for i in active}
                selected_ids.update(d["id"] for d in documents[:self.top_k] if d["id"] not in fully_excluded)
                selected = [d for d in documents if d["id"] in selected_ids]
            cluster_answers = {c["id"]: c["answer"] for c in trace["answer_clusters"]}
            generation_conflicts = [{"cluster_pair": pair, "answers": [cluster_answers[c] for c in pair]}
                                    for pair in trace["unresolved_noise"]]
            flat_degeneration = degenerate and example["dataset"] == "conditionalqa"
            trace.update(generation_contract="flat" if flat_degeneration else
                         "task_native" if example["dataset"] in NATIVE_TASK_DATASETS else "condition_first",
                         unresolved_noise_forwarded=bool(generation_conflicts) and not flat_degeneration)
            prompt = tree_prompt(example, selected, trace["branches"], generation_conflicts)
            _, response = request("tree_generation", prompt, self.config.generation_max_tokens)
            # ConditionalQA adds brief reasoning only on the split path; unsplit uses Flat exactly.
            # Reasoning remains in the saved raw response/trace and is not part of scored answers.
            # Recovery must accept the same native fields as the prompt, including a lone FaithEval answer.
            parser_method = "flat" if example["dataset"] in NATIVE_TASK_DATASETS else "cam_rag"
            prediction, _ = parse_structured(response["text"], selected, example["dataset"],
                                             parser_method, response["finish_reason"])
            if prediction["parse_error"]:
                raise StageOutputError("Tree generation: " + prediction["parse_error"])
            trace["status"] = "complete"
        except StageOutputError as error:
            trace.update(status="model_output_error", error=str(error))
            prediction = {"answers": [], "final_answer": "", "parse_error": str(error)}
        usage = {key: sum(c["response"]["usage"].get(key, 0) for c in trace["calls"] if not c["reused"])
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        trace["logical_usage"] = {key: sum(c["response"]["usage"].get(key, 0) for c in trace["calls"])
                                  for key in usage}
        trace["total_ms"] = 1000 * (time.perf_counter() - started)
        trace["logical_stage_requests"] = len(trace["calls"])
        trace["stage_requests"] = sum(not c["reused"] for c in trace["calls"])
        trace["logical_llm_calls"] = sum(c["response"]["request_count"] for c in trace["calls"])
        trace["llm_calls"] = sum(c["response"]["request_count"] for c in trace["calls"] if not c["reused"])
        trace["logical_truncation_retries"] = trace["logical_llm_calls"] - trace["logical_stage_requests"]
        trace["truncation_retries"] = trace["llm_calls"] - trace["stage_requests"]
        return {"evidence_ids": [d["id"] for d in selected],
                "retrieval_scores": [d["retrieval_score"] for d in selected], "retrieval_ms": retrieval_ms,
                "prompt": "\n\n".join(c["prompt"] for c in trace["calls"]),
                "raw_response": json.dumps([{ "stage": c["stage"], "text": c["response"]["text"]} for c in trace["calls"]], ensure_ascii=False),
                "usage": usage, "llm_calls": trace["llm_calls"], "truncation_retries": trace["truncation_retries"],
                "finish_reason": "length" if any(c["response"]["finish_reason"] == "length" for c in trace["calls"]) else "stop",
                "generation_ms": sum(c["latency_ms"] for c in trace["calls"]), "prediction": prediction,
                "cam_trace": trace}
