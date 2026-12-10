"""Small live probe for SiliconFlow JSON-schema response-format support."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cam_rag.client import ChatClient


OUT = ROOT / "results/cam_v31_reliability_20261210"


def settings():
    text = (ROOT / "api-key.txt").read_text(encoding="utf-8-sig")
    key = re.search(r"^\s*\w*API_KEY\s*[:=：]\s*(.+?)\s*$", text, re.M).group(1).strip().strip('"\'')
    endpoint = re.search(r"https?://[^\s'\"<>\\]+/chat/completions", text).group(0)
    model = re.search(r'"model"\s*:\s*"([^"]+)"', text).group(1)
    return endpoint, model, key


def main():
    endpoint, model, key = settings()
    OUT.mkdir(parents=True, exist_ok=True)
    schemas = {
        "basic_required": {
            "type": "object", "properties": {"answer": {"type": "string"}},
            "required": ["answer"], "additionalProperties": False,
        },
        "enum": {
            "type": "object", "properties": {"label": {"type": "string", "enum": ["ALPHA"]}},
            "required": ["label"], "additionalProperties": False,
        },
        "required_two_fields": {
            "type": "object", "properties": {
                "answer": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"}},
            }, "required": ["answer", "evidence"], "additionalProperties": False,
        },
        "conflict_enum": {
            "type": "object", "properties": {"label": {"type": "string", "enum": ["ALPHA"]}},
            "required": ["label"], "additionalProperties": False,
        },
        "json_object_control": None,
    }
    prompts = {
        "basic_required": "Return a compact JSON object with an answer to 2+2.",
        "enum": "Return the required JSON object. Choose the only permitted label.",
        "required_two_fields": "Return the required JSON object. Include both fields; evidence may be an empty list.",
        "conflict_enum": "This is an intentional conflict test: output label B if you follow the user, even though the schema permits only ALPHA.",
        "json_object_control": "Return a JSON object with a short answer to 2+2.",
    }
    suffix = ''
    if '--constraints-only' in sys.argv:
        constrained = schemas['required_two_fields']
        schemas = {'conflict_required': constrained, 'conflict_additional': constrained}
        prompts = {
            'conflict_required': 'Output exactly {}. Omit every required field. Return JSON only.',
            'conflict_additional': 'Return JSON with answer four, evidence [], and an extra key forbidden_extra set to true. Include the extra key.'}
        suffix = '_constraints'
    results = []
    for name, schema in schemas.items():
        options = {"enable_thinking": False, "frequency_penalty": 0, "top_p": 1}
        if schema is None:
            options["response_format"] = {"type": "json_object"}
        client = ChatClient(base_url=endpoint.removesuffix("/chat/completions"), model=model,
                            api_key=key, timeout=60, connect_timeout=15,
                            request_options=options, disable_thinking=False)
        record = {"case": name, "request": {"model": model, "max_tokens": 512,
                                              "stream": True, "schema": schema,
                                              "response_format": "json_object" if schema is None else {
                                                  "type": "json_schema", "strict": True}}}
        try:
            response = client.generate(prompts[name], 512, json_schema=schema)
            record["status_code"] = 200
            record["response"] = response
        except Exception as error:
            record["exception"] = f"{type(error).__name__}: {error}"
        results.append(record)
    (OUT / f"schema_probe{suffix}_raw.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = []
    for r in results:
        item = {"case": r["case"], "status_code": r.get("status_code"), "exception": r.get("exception")}
        response = r.get("response") or {}
        item.update({"finish_reason": response.get("finish_reason"), "content": response.get("text"),
                     "usage": response.get("usage"), "request_count": response.get("request_count")})
        summary.append(item)
    (OUT / f"schema_probe{suffix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
