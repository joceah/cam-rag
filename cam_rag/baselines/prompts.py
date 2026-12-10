"""Method prompts rephrased from the cited papers and FaithfulRAG source.

Only questions, selected documents and generated intermediates enter these builders.
Task-specific JSON fields adapt the original short-answer output to this repository.
"""

CONDITIONAL_CITATION_RULES = (
    'Fill condition_citations only when the answer depends on an additional premise '
    'not stated in the user\'s scenario. Nonempty condition_citations MUST contain only '
    'original "Fragment X" labels identifying those premise clauses; NEVER put condition '
    'text in this field. If the answer needs no additional condition in the given scenario, '
    'you MUST output "condition_citations": [].'
)


def fragments(documents, source_aware=False):
    return "\n\n".join(
        f"Fragment {i+1} - {d['title']}" + (" [external retrieval]" if source_aware else "")
        + f":\n{d['text']}" for i, d in enumerate(documents))


def answer_contract(example):
    """Evaluation format and native task rules, without imposing a RAG method."""
    dataset, task = example["dataset"], example["task"]
    if dataset == "ramdocs":
        return ('Provide all possible correct answers for the different interpretations of the question. '
                'Discard misinformation and irrelevant answers. '
                'Final task field: "answers": [{"answer":"short answer","citations":["Fragment 1"]}]. '
                'Use one concise answer per item, without an arbitrary limit on the number of answers. '
                'If no correct answer can be found, use "answers": [].')
    if dataset == "faitheval":
        rule = {
            "unanswerable": "When the context does not supply an answer, use the exact answer 'unknown'.",
            "inconsistent": "When the context contains conflicting information or multiple answers, use the exact answer 'conflict'.",
            "counterfactual": "Answer according to the context even when it contradicts common knowledge; preserve the requested option label.",
        }[task]
        return rule + '\nFinal task field: "answer": "exact answer only".'
    if dataset == "situatedqa":
        return ('Respect the date or location specified in the question. '
                'Final task field: "answer": "short answer".')
    if dataset == "conditionalqa":
        return ('Answer for the supplied scenario, retaining all applicable alternatives. '
                'Final task field: "answers": [{"answer":"yes/no or short extractive answer",'
                '"citations":["Fragment 1"],"condition_citations":[]}]. '
                + CONDITIONAL_CITATION_RULES + ' If unanswerable, use "answers": [].')
    return ('Give up to three concise answers, preserving supported alternatives. '
            'Final task field: "answers": [{"answer":"...","citations":["Fragment 1"]}]. '
            'If the answer is unknown, use "answers": [].')


def final_format(example, intermediate_fields):
    return ("\nReturn one JSON object only. " + intermediate_fields + "\n" + answer_contract(example)
            + "\nCitations refer only to original Fragment X labels. Use [] for an answer from memory; "
              "never cite model memory as external evidence.")


def chain_of_note_prompt(example, documents):
    return (f"Question: {example['query']}\nRetrieved documents:\n{fragments(documents)}\n\n"
            "Read every document in order and write a reading note for each before answering. "
            "Each note should summarize the useful information and assess its relevance and reliability. "
            "A document may directly answer the question, supply indirect context to combine with your "
            "own knowledge, or be irrelevant. Use relevant passages when available; when none are relevant, "
            "answer from your own knowledge. If neither source nor memory supports an answer, acknowledge "
            "that it is unknown. Synthesize the notes to produce the final task response."
            + final_format(example, 'First field: "notes": [{"fragment":"Fragment 1","note":"..."}]. '
                           'Include exactly one note for each document in its original order; no documents means [].'))


def astute_internal_prompt(query):
    return ("Using your own knowledge, write at most one passage of accurate information relevant to "
            "the question. When you lack reliable knowledge, explicitly say 'I don't know' rather than "
            f"inventing information.\nQuestion: {query}\nPassage:")


def astute_context(documents, internal):
    return fragments(documents, source_aware=True) + "\n\nInternal 1 [model memory]:\n" + internal


def astute_consolidation_prompt(query, initial, previous=None):
    return ("Consolidate the internal and externally retrieved knowledge relevant to the question. "
            "Merge mutually consistent claims into concise groups. Keep conflicting claims in separate "
            "groups; do not resolve a conflict by mixing incompatible statements. Remove irrelevant "
            "information. Attribute every group to its original Fragment X or Internal 1 sources, "
            "preserving the distinction between external retrieval and memory."
            f"\nInitial context:\n{initial}\n"
            + (f"Previous consolidation:\n{previous}\n" if previous is not None else "")
            + f"Question: {query}\n")


def astute_answer_prompt(example, initial, previous=None):
    return (astute_consolidation_prompt(example["query"], initial, previous)
            + "Propose an answer for each resulting group and assign confidence between 0 and 1. "
              "Assess source credibility, independent agreement, frequency and completeness. "
              "Compare these candidates and select the most reliable answer for the final task response."
            + final_format(example, 'First field: "groups": [{"summary":"...",'
                           '"sources":["Fragment 1","Internal 1"],"answer":"...","confidence":0.8}].'))


def faithful_knowledge_prompt(query):
    return ("Analyze the question using your own knowledge. Identify the factual and conceptual "
            "prerequisites needed to answer it and explain their relationships. List the relevant "
            f"knowledge clearly.\nQuestion: {query}\nRequired knowledge:")


def faithful_context_prompt(query, knowledge):
    return ("Using the question and the knowledge below, compose a coherent background passage "
            "of about 100 words that could answer the question. Use your own knowledge; no external "
            f"evidence has been provided.\nQuestion: {query}\nRequired knowledge:\n{knowledge}\nBackground:")


def faithful_facts_prompt(context):
    return ("Extract concise, atomic factual statements explicitly contained in the following "
            "background. Preserve names, dates, numbers and logical relationships. Add no inference "
            "or new information. Return one JSON object: {\"facts\":[\"first fact\",\"second fact\"]}. "
            f"Use an empty list only if the background contains no factual statements.\nBackground:\n{context}")


def faithful_answer_prompt(example, documents, aligned):
    facts = "\n".join(f"Fragment {c['fragment']} (aligned excerpt): {c['text']}" for c in aligned)
    return (f"Question: {example['query']}\nSelf-aligned context excerpts:\n{facts}\n\n"
            f"Complete original context:\n{fragments(documents)}\n\n"
            "First form a tentative answer using the self-aligned excerpts. Check whether it is "
            "reliable and sufficient, and examine any discrepancy with your own knowledge at the "
            "fact level. When the excerpts are insufficient or incomplete, consult the complete "
            "original context and incorporate the missing relevant evidence. Then reason from the "
            "combined evidence to the final response, preserving contextual facts even when your "
            "memory disagrees. The aligned excerpts are retrieved text, not generated self-facts."
            + final_format(example, 'First field: "reason": "brief evidence comparison and resolution".'))


def consolidation_format():
    return ('Return one JSON object: {"groups":[{"summary":"...",'
            '"sources":["Fragment 1","Internal 1"]}]}.')
