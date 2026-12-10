"""CAM-RAG V3.1 flat arbitration with the complete legacy V2 tree path retained."""

import json
import threading
import time
from itertools import combinations

from jsonschema import ValidationError, validate

from cam_rag.client import TRUNCATION_RETRY_POLICY
from cam_rag.method import PROMPT_VERSIONS
from cam_rag.method.abduction import (JOINT_ABDUCTION_SCHEMA, NORMALIZATION_POLICY,
                                      abduction_format_retry_prompt, joint_abduction_prompt,
                                      joint_abduction_schema, parse_joint_abduction,
                                      arbitrate, validate_joint_abduction)
from cam_rag.method.claims import (VALIDATION_POLICY, claim_batch_schema, claim_prompt, claim_schema,
                                   index_sentences, materialize_claims)
from cam_rag.method.config import StageOutputError
from cam_rag.method.conflicts import cluster_claims, smoothed_weights
from cam_rag.method.generation import (CITATION_POLICY, NATIVE_TASK_DATASETS, route, select_evidence,
                                       tree_prompt)
from cam_rag.method.splitting import SPLIT_POLICY, build_tree, conditional_proposals, leaves, residual_nodes
from cam_rag.structured import first_json_object, parse_structured


class CamPipeline:
    def __init__(self, retriever, client, config, top_k, pool_size, variant="a1"):
        self.retriever, self.client, self.config = retriever, client, config
        self.top_k, self.pool_size = top_k, pool_size
        if variant not in ("v2", "a0", "a1", "a2"):
            raise ValueError("Unknown CAM variant")
        self.variant = variant
        self.local_inference_lock = threading.Lock()

    def encode_texts(self, texts):
        with self.local_inference_lock:
            return self.retriever.encode_texts(texts)

    def run(self, example, replay=None):
        if replay is not None and replay.get("method_version") not in ("v2", "v3.1"):
            raise ValueError("CAM-RAG replay requires a V2 or V3.1 trace")
        if replay is not None and replay.get("client_retry_policy") != TRUNCATION_RETRY_POLICY:
            raise ValueError("Replay requires the same truncated-response retry policy")
        started = time.perf_counter()
        with self.local_inference_lock:
            retrieval_start = time.perf_counter()
            documents, _ = self.retriever.candidate_pool(example["query"], example["evidence"], self.pool_size)
            retrieval_ms = 1000 * (time.perf_counter() - retrieval_start)
        trace = {"method_version": "v2", "client_retry_policy": TRUNCATION_RETRY_POLICY,
                 "prompt_versions": dict(PROMPT_VERSIONS), "claim_validation_policy": VALIDATION_POLICY,
                 "split_policy": SPLIT_POLICY, "abduction_normalization_policy": NORMALIZATION_POLICY,
                 "abduction_format_retries": 0, "claim_extraction_failed": False,
                 "citation_policy": CITATION_POLICY,
                 "candidate_ids": [d["id"] for d in documents],
                 "calls": [], "branches": [], "rejected_claims": [], "constraint_filtered_count": 0}
        selected = []

        def request_key(stage, prompt, budget, schema, validation_schema):
            return stage, prompt, budget, json.dumps([schema, validation_schema], sort_keys=True)

        recorded = {request_key(c["stage"], c["prompt"], c["max_tokens"], c["schema"], c["validation_schema"]): c
                    for c in (replay or {}).get("calls", []) if c["response"]["finish_reason"] == "stop"}

        def request(stage, prompt, budget, schema=None, validation_schema=None, parser=None):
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
                data = parser(response["text"]) if parser else first_json_object(response["text"])
                validate(data, validation_schema)
            except ValidationError as error:
                raise StageOutputError(f"{stage}: invalid structured output: {error.message}") from error
            if parser:
                trace["calls"][-1]["normalized_output"] = data
            return data, response

        try:
            claims = []
            sentence_tables = index_sentences(documents)
            for start in range(0, len(documents), self.config.claim_batch_size):
                batch = documents[start:start + self.config.claim_batch_size]
                stage = f"answer_extraction:{start}"
                try:
                    data, _ = request(stage, claim_prompt(example["query"], batch, sentence_tables),
                                      self.config.claim_max_tokens, claim_schema(batch, self.config.claim_max_answers),
                                      claim_batch_schema(batch, self.config.claim_max_answers))
                except StageOutputError as error:
                    trace.update(claim_extraction_failed=True,
                                 claim_extraction_failure={"stage": stage, "reason": str(error)},
                                 fallback_reason="claim_extraction_failed")
                    claims = []
                    break
                accepted, rejected = materialize_claims(data, batch, len(claims), sentence_tables)
                claims.extend(accepted)
                trace["rejected_claims"].extend(rejected)
                trace["constraint_filtered_count"] += sum(r["gate"] == "A" for r in rejected)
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
            if len(selected_clusters) > 1 and self.variant not in ("a1", "a2"):
                prompt = joint_abduction_prompt(example["query"], selected_clusters, claims)
                wire_schema = joint_abduction_schema(selected_clusters, claims)
                for attempt in range(2):
                    data = None
                    stage = "joint_abduction" if attempt == 0 else "joint_abduction:format_retry"
                    try:
                        data, _ = request(stage, prompt, self.config.abduction_max_tokens,
                                          schema=wire_schema, validation_schema=JOINT_ABDUCTION_SCHEMA,
                                          parser=lambda text: parse_joint_abduction(text, selected_clusters, claims))
                    except StageOutputError as error:
                        trace["rejected_attributions"].append(
                            {"kind": "joint_output", "proposal": data, "reason": str(error)})
                        if attempt == 0:
                            trace["abduction_format_retries"] = 1
                            prompt = abduction_format_retry_prompt(
                                example["query"], trace["calls"][-1]["response"]["text"], selected_clusters, claims)
                    else:
                        accepted, rejected = validate_joint_abduction(data, selected_clusters, claims)
                        attributions.extend(accepted)
                        trace["rejected_attributions"].extend(rejected)
                        break
            active, excluded = arbitrate(attributions, weights, clusters, self.config.noise_weight_margin)
            trace["excluded"] = [{**r, "claim_id": claims[r["index"]]["id"],
                                   "evidence_id": claims[r["index"]]["source_id"],
                                   "by_evidence_id": claims[r["by"]]["source_id"]} for r in excluded]
            trace["unresolved_noise"] = [item["cluster_pair"] for item in attributions
                                         if item["is_conflict"] and item["relation"] == "Noise"
                                         and all(p in active for p in item["pair"])]
            proposals = []
            claim_vectors = None
            if self.variant != "v2":
                from cam_rag.method.joint_evidence import run_flat
                # Flat variants retain the full candidate pool for Claim-local arbitration.
                selected = documents
                response = run_flat(example, selected, claims, sentence_tables, active, trace, request,
                                    self.variant, self.config.generation_max_tokens, self.config.recover_claims)
                prediction, _ = parse_structured(response["text"], selected, example["dataset"], "flat",
                                                 response["finish_reason"])
                if prediction["parse_error"]:
                    raise StageOutputError("Flat generation: " + prediction["parse_error"])
            else:
                proposals = conditional_proposals(attributions, active, self.encode_texts, claims)
                # Restore the original sentence representation; membership stays Claim-local and exclusive.
                claim_vectors = self.encode_texts([c["support_span"] for c in claims]) if proposals else None
                trace["conditional_proposal_count"] = len(proposals)
                tree = build_tree(active, proposals, claim_vectors, weights, labels, self.config, claims)
                trace["tree"] = tree
                nodes, trace["routing"] = route(tree, example, self.encode_texts)
                tree_leaves = leaves(tree)
                degenerate = len(tree_leaves) == 1
                trace.update(generation_mode="single_call", tree_leaf_count=len(tree_leaves),
                             strict_degeneration=degenerate, arbitration_applied_to_generation=not degenerate)
                if degenerate:
                    # Strict degeneration restores the exact dense Top-K and standard CF request.
                    selected = documents[:self.top_k]
                    trace["branches"] = [{"node_id": "root", "conditions": [],
                                          "evidence_ids": [d["id"] for d in selected]}]
                else:
                    trace["evidence_selection"] = {}
                    selected, trace["branches"] = select_evidence(
                        nodes, claims, documents, self.top_k, residual_nodes(tree), trace["evidence_selection"])
                selected_labels = {doc["id"]: f"Fragment {i+1}" for i, doc in enumerate(selected)}
                generation_conflicts = [
                    {"cluster_pair": item["cluster_pair"], "answers": [claims[p]["answer"] for p in item["pair"]],
                     "passages": [selected_labels[claims[p]["source_id"]] for p in item["pair"]]}
                    for item in attributions if item["cluster_pair"] in trace["unresolved_noise"]
                    and all(claims[p]["source_id"] in selected_labels for p in item["pair"])]
                trace.update(generation_contract="condition_first" if degenerate else
                             "task_native" if example["dataset"] in NATIVE_TASK_DATASETS else "condition_first",
                             unresolved_noise_forwarded=bool(generation_conflicts) and not degenerate)
                prompt = tree_prompt(example, selected, trace["branches"], generation_conflicts,
                                     trace.get("evidence_selection", {}).get("residual_claims", []))
                _, response = request("tree_generation", prompt, self.config.generation_max_tokens)
                # The unsplit parser follows CF too; split native tasks keep their task adapter.
                parser_method = ("condition_first" if degenerate else
                                 "flat" if example["dataset"] in NATIVE_TASK_DATASETS else "cam_rag")
                trace["citation_aliases"] = {} if degenerate else {
                    label: f"Fragment {i+1}" for i in range(len(selected)) for label in (f"P{i+1}", f"[P{i+1}]")}
                prediction, _ = parse_structured(response["text"], selected, example["dataset"],
                                                 parser_method, response["finish_reason"], trace["citation_aliases"])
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
