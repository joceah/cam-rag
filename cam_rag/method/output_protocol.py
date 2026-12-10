"""Finite format-only retries; no scoring, answer completion or citation invention."""

import json
import re

from cam_rag.method.config import StageOutputError
from cam_rag.structured import prediction_schema


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_object(text):
    """Strip only a complete code fence; reject extra values and malformed delimiters."""
    clean = text.strip()
    if clean.startswith('```') and clean.endswith('```'):
        clean = clean.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    try:
        value = json.loads(clean, object_pairs_hook=unique_object)
    except ValueError as error:
        raise StageOutputError(f"Invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise StageOutputError("Expected one JSON object")
    return value


def final_schema(example, documents):
    schema = prediction_schema(example['dataset'], 'flat', len(documents))
    # RAMDocs contract has no arbitrary limit on the number of answers.
    if example['dataset'] == 'ramdocs':
        schema['properties']['answers'].pop('maxItems', None)
    return schema


def decode_final(text):
    """Normalize a unique labelled complete answer array, never its contents."""
    try:
        data = decode_object(text)
        if set(data) == {'reasoning', 'answers'} and isinstance(data['reasoning'], str):
            return {'answers': data['answers']}
        return data
    except StageOutputError as original:
        wrappers = list(re.finditer(r'(?m)^[ \t]*\{\s*"reasoning"\s*:', text))
        if len(wrappers) == 1:
            start = wrappers[0].start()
            prefix = text[:start].strip()
            if '{' not in prefix and '[' not in prefix:
                candidate = text[start:].strip()
                try:
                    # Only a single absent outer brace; all strings and arrays must decode.
                    data = json.loads(candidate if candidate.endswith('}') else candidate + '}',
                                      object_pairs_hook=unique_object)
                except ValueError:
                    pass
                else:
                    if set(data) == {'reasoning', 'answers'} and isinstance(data['reasoning'], str) and isinstance(data['answers'], list):
                        return {'answers': data['answers']}
        # Historical flat prompts elicited `reasoning: ...\nanswers: [...]`, or
        # a complete answer array inside an outer object missing only its final }.
        markers = list(re.finditer(r'(?m)^\s*(?:answers\s*:|\{\s*"answers"\s*:)\s*(?=\[)', text))
        if len(markers) != 1:
            raise original
        marker = markers[0]
        prefix = text[:marker.start()].strip()
        if '{' in prefix or '[' in prefix:
            raise original
        try:
            value, end = json.JSONDecoder(object_pairs_hook=unique_object).raw_decode(text, marker.end())
        except ValueError:
            raise original
        if not isinstance(value, list) or text[end:].strip():
            raise original
        return {'answers': value}


def format_request(request, trace, stage, prompt, budget, schema, validation_schema=None):
    """One format retry for either flat stage, using the same frozen input and schema."""
    for attempt in range(2):
        name = stage if not attempt else stage + ':format_retry'
        try:
            data, response = request(name, prompt, budget, schema,
                                     validation_schema if validation_schema is not None else schema,
                                     parser=decode_final if stage == 'flat_generation' else decode_object)
            # Keep the original response in calls; only the parser-facing text is normalized.
            normalized = json.dumps(data, ensure_ascii=False)
            trace['calls'][-1]['format_normalized'] = normalized != response['text'].strip()
            return data, {**response, 'text': normalized}
        except StageOutputError as error:
            trace.setdefault('format_errors', []).append({'stage': name, 'error': str(error)})
            if attempt:
                raise
            invalid = trace['calls'][-1]['response']['text']
            prompt += ('\nPrevious response failed FORMAT validation: ' + str(error)
                       + '\nPrevious response:\n' + invalid
                       + '\nReturn exactly one complete JSON object matching the same schema. '
                         'Correct only formatting/types/references using the supplied original input. '
                         'Do not invent answers or missing evidence; withdraw unsupported citations. '
                         'No prose, markdown, or multiple JSON objects.')
