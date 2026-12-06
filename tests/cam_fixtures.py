"""Explicit gate metadata for offline protocol tests; these do not test LLM semantics."""

from cam_rag.method.claims import split_sentences
from cam_rag.method.splitting import SplitProposal


def query_frame(target, relation, dimensions):
    return {"target_entity": target, "query_relation": relation,
            "explicit_constraints": [], "unspecified_dimensions": list(dimensions)}


GAME_FRAME = query_frame("Tom Clancy's Rainbow Six Siege", "match duration", ["mode"])


def claim_value(answer, statement, sentence_ids, local_scope=()):
    return {"answer": answer, "statement": statement, "sentence_ids": sentence_ids,
            "satisfies_all_constraints": True, "constraint_violation": "",
            "validation_status": "valid", "validation_reason": "Stipulated in this offline protocol fixture",
            "local_scope": list(local_scope)}


def extraction_output(data, frame):
    return {"query_frame": frame, "claims": data}


def grounded_document(doc, passage_index=1):
    """Original sentences plus stipulated validity, for arithmetic and budget tests only."""
    table = {f"P{passage_index}-S{i}": text for i, text in enumerate(split_sentences(doc["text"]), 1)}
    sid = next(iter(table))
    return {**doc, "source_id": doc["id"], "sentence_ids": [sid], "sentence_table": table,
            "support_span": table[sid], "answer": doc["title"], "local_scope": [],
            "satisfies_all_constraints": True, "constraint_violation": "", "validation_status": "valid",
            "query_frame": query_frame("fixture target", "fixture relation", ["scope", "mode", "version"])}


def scope_support(claim, dimension, value):
    return {"dimension": dimension, "value": value, "sentence_ids": claim["sentence_ids"],
            "support_span": claim["support_span"], "claim_id": claim["id"], "source_id": claim["source_id"]}


def checked_proposal(anchors, conditions, vectors, claims, dimension="scope"):
    return SplitProposal(anchors, conditions, vectors,
                         tuple(scope_support(claims[i], dimension, c) for i, c in zip(anchors, conditions)))


def certify_node(node, claims, anchor):
    """Stipulate path checks to isolate selection/routing from the separate semantic gate tests."""
    node["anchor_index"] = anchor
    node["condition_scopes"] = [{"dimension": "scope", "value": c} for c in node["conditions"]]
    node["path_support"] = {claims[i]["id"]: [scope_support(claims[i], "scope", c) for c in node["conditions"]]
                            for i in node["indices"]}
    node["residual_indices"] = []
    return node


def pair_checks(claims, conditions, dimension="scope"):
    return {"reason_type": "conditional_coexistence", **{
        f"{field}_{side}": value for side, claim, condition in zip(("a", "b"), claims, conditions)
        for field, value in (("claim_status", "valid"), ("scope", {
            k: v for k, v in scope_support(claim, dimension, condition).items()
            if k in ("dimension", "value", "sentence_ids")}))}}


def cluster_metadata(cluster_id, claim_id, condition, sentence_ids, dimension="scope"):
    return {"cluster_id": cluster_id, "claim_id": claim_id, "condition": condition,
            "scope": {"dimension": dimension, "value": condition, "sentence_ids": sentence_ids} if condition else None,
            "claim_status": "valid"}
