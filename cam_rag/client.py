"""Small OpenAI-compatible chat client; credentials stay in environment variables."""

import json
import threading
import time
from urllib.parse import urlsplit

import requests

TRUNCATION_RETRY_POLICY = "length-retry-once-frequency-penalty-0.2-v1"


def read_completion_stream(response):
    """Collect one SSE completion, including the separate final usage event."""
    fragments, usage, finish_reason = [], {}, None
    for line in response.iter_lines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        if chunk.get("error"):
            raise RuntimeError("Model stream error: " + json.dumps(chunk["error"], ensure_ascii=False)[:2000])
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("choices"):
            choice = chunk["choices"][0]
            content = choice.get("delta", {}).get("content")
            if content:
                fragments.append(content)
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
    if finish_reason is None:
        raise RuntimeError("Model stream ended without a completion finish_reason")
    return {"text": "".join(fragments), "usage": usage, "finish_reason": finish_reason}


class ChatClient:
    def __init__(self, base_url, model, api_key=None, timeout=120, proxy=None, connection_retries=0, connect_timeout=10,
                 disable_thinking=False, request_options=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.connection_retries = connection_retries
        self.connect_timeout = connect_timeout
        self.proxy = proxy
        self.disable_thinking = disable_thinking
        self.request_options = request_options or {}
        self.sessions = threading.local()

    def generate(self, prompt, max_tokens=1024, json_schema=None):
        body = {"model": self.model, "messages": [
            {"role": "system", "content": "You are an AI assistant who answers questions based on given context."},
            {"role": "user", "content": prompt},
        ], "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(self.request_options)
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "cam_rag_output", "strict": True, "schema": json_schema}}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        if not hasattr(self.sessions, "client"):
            session = requests.Session()
            if self.proxy:
                session.trust_env = False
                session.proxies = {"http": self.proxy, "https": self.proxy}
            elif urlsplit(self.url).hostname in ("localhost", "127.0.0.1", "::1"):
                session.trust_env = False
            self.sessions.client = session
        attempts = []
        for truncation_attempt in range(2):
            wire_body = {**body, **({"frequency_penalty": 0.2} if truncation_attempt else {})}
            for connection_attempt in range(self.connection_retries + 1):
                try:
                    response = self.sessions.client.post(self.url, json=wire_body, headers=headers,
                                                         timeout=(self.connect_timeout, self.timeout), stream=True)
                    try:
                        if response.status_code >= 400:
                            error = RuntimeError(f"Model service returned HTTP {response.status_code} on generation attempt "
                                                 f"{truncation_attempt+1}: {response.text.strip()[:2000]}")
                            error.completed_attempts = list(attempts)
                            error.request_count = len(attempts) + 1
                            raise error
                        result = read_completion_stream(response)
                    finally:
                        response.close()
                    break
                except requests.exceptions.ConnectionError as error:
                    if connection_attempt == self.connection_retries:
                        raise
                    print(f"LLM {type(error).__name__}; reconnect {connection_attempt+1}/{self.connection_retries} in 5s", flush=True)
                    time.sleep(5)
            attempts.append({**result,
                             "frequency_penalty": wire_body.get("frequency_penalty")})
            if result["finish_reason"] != "length":
                break
        usage = {key: sum(a["usage"].get(key, 0) for a in attempts)
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        return {"text": attempts[-1]["text"], "finish_reason": attempts[-1]["finish_reason"],
                "usage": usage, "request_count": len(attempts), "attempts": attempts}
