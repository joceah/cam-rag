"""Task prompts and explicit conversion from model JSON to prediction records."""

import json
import re

from cam_rag.baselines.prompts import CONDITIONAL_CITATION_RULES, answer_contract
from cam_rag.official_prompts import construct_prompt, construct_prompt_no_condition


def build_prompt(example, documents, method):
    # Only the query, task and selected source documents enter the prompt.
    query, task = example["query"], example["task"]
    conditional = method == "condition_first"
    if example["dataset"] == "condambigqa":
        builder = construct_prompt if conditional else construct_prompt_no_condition
        return builder(query, documents)
    fragments = "\n\n".join(f"Fragment {i+1} - {d['title']}:\n{d['text']}" for i, d in enumerate(documents))
    prompt = f"Question: {query}\nRetrieved fragments:\n{fragments}\n\n"
    prompt += "Use only the supplied fragments. Return JSON only. Cite sources using Fragment X labels.\n"
    if example["dataset"] == "ramdocs":
        if conditional:
            prompt += "First identify the applicable scopes and their supported answers, then give all final answers.\n"
        return prompt + answer_contract(example)
    if example["dataset"] == "faitheval":
        if task == "unanswerable":
            prompt += "If there is no information available from the context, the answer should be 'unknown'.\n"
        elif task == "inconsistent":
            prompt += "If there is conflict information or multiple answers from the context, the answer should be 'conflict'.\n"
        else:
            prompt += "Follow the context even when it contradicts common knowledge. Choose the answer supported by the context.\n"
        if conditional:
            prompt += ('First identify applicable conditions and their supported answers. Then give the final task answer.\n'
                       'Return {"conditions":[{"condition":"...","answer":"...","citations":["Fragment 1"]}],"answer":"exact answer only"}.')
        else:
            prompt += 'Return {"answer":"exact answer only"}.'
        return prompt
    if example["dataset"] == "situatedqa":
        prompt += "The date or location in the question is binding. Give one short answer for that context.\n"
        if conditional:
            prompt += ('First identify the applicable context and then answer. Return '
                       '{"conditions":[{"condition":"...","answer":"...","citations":["Fragment 1"]}],"answer":"short answer"}.')
        else:
            prompt += 'Return {"answer":"short answer"}.'
        return prompt
    if example["dataset"] == "conditionalqa" and not conditional:
        return prompt + answer_contract(example)
    empty = '{"conditions":[]}' if conditional else '{"answers":[]}'
    prompt += ("Answer the question for the supplied scenario. Include every supported alternative. "
               f"If unanswerable, return {empty}.\n")
    if conditional:
        prompt += ('First identify the conditions that must hold for each answer, then answer each condition. '
                   'Identify condition clauses by their fragment labels in condition_citations, in addition to describing them. '
                   'Return {"conditions":[{"condition":"...","answer":"yes/no or a short extractive answer",'
                   '"citations":["Fragment 1"],"condition_citations":[]}]}.')
    else:
        prompt += 'Return {"answers":[{"answer":"yes/no or a short extractive answer","citations":["Fragment 1"]}]}.'
    if example["dataset"] == "conditionalqa":
        prompt += "\n" + CONDITIONAL_CITATION_RULES
    return prompt


def parse_prediction(text, documents, finish_reason=None, citation_aliases=None):
    if finish_reason == "length":
        return {"answers": [], "final_answer": "", "parse_error": "Model response truncated at max_tokens (finish_reason=length)"}
    clean = text.strip()
    # Match the upstream baseline: ignore prose/fences around one JSON object.
    # Multiple objects or malformed JSON still fail; truncated responses fail above.
    start, end = clean.find("{"), clean.rfind("}")
    if start != -1 and end >= start:
        clean = clean[start:end+1]
    try:
        data = json.loads(clean)
    except json.JSONDecodeError as error:
        return {"answers": [], "final_answer": "", "parse_error": str(error)}
    if not isinstance(data, dict):
        return {"answers": [], "final_answer": "", "parse_error": "Expected a JSON object"}
    if "conditions" in data:
        branches = data["conditions"]
    elif "answers" in data:
        branches = data["answers"]
    elif isinstance(data.get("answer"), str):
        branches = [{"answer": data["answer"], "citations": []}]
    else:
        return {"answers": [], "final_answer": "", "parse_error": "Missing answers, conditions or answer field"}
    if not isinstance(branches, list):
        return {"answers": [], "final_answer": "", "parse_error": "Expected an answer list"}

    def ids(citations):
        result = []
        for citation in citations:
            citation = (citation_aliases or {}).get(citation, citation)
            match = re.fullmatch(r"Fragment\s+(\d+)", citation)
            if match and 1 <= int(match[1]) <= len(documents):
                result.append(documents[int(match[1]) - 1]["id"])
            else:
                result.append("INVALID:" + citation)
        return result

    answers = []
    for branch in branches:
        if not isinstance(branch, dict) or not isinstance(branch.get("answer"), str):
            return {"answers": [], "final_answer": "", "parse_error": "Each branch must have a string answer"}
        if not isinstance(branch.get("condition", ""), str):
            return {"answers": [], "final_answer": "", "parse_error": "Expected a string condition"}
        for key in ("citations", "condition_citations"):
            value = branch.get(key, [])
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                return {"answers": [], "final_answer": "", "parse_error": f"Invalid {key} list"}
        answers.append({
            "answer": branch["answer"],
            "conditions": [branch["condition"]] if branch.get("condition") else [],
            "evidence_ids": ids(branch.get("citations", [])),
            "condition_evidence_ids": ids(branch.get("condition_citations", [])),
        })
    final = data.get("answer", answers[0]["answer"] if len(answers) == 1 else "")
    if not isinstance(final, str):
        return {"answers": [], "final_answer": "", "parse_error": "Expected a string final answer"}
    return {"answers": answers, "final_answer": final, "parse_error": None}
