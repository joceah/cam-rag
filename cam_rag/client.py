"""Small OpenAI-compatible chat client; credentials stay in environment variables."""

import threading
import time
from urllib.parse import urlsplit

import requests


class ChatClient:
    def __init__(self, base_url, model, api_key=None, timeout=120, proxy=None, connection_retries=0, connect_timeout=10):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.connection_retries = connection_retries
        self.connect_timeout = connect_timeout
        self.proxy = proxy
        self.sessions = threading.local()

    def generate(self, prompt, max_tokens=1024, json_schema=None):
        body = {"model": self.model, "messages": [
            {"role": "system", "content": "You are an AI assistant who answers questions based on given context."},
            {"role": "user", "content": prompt},
        ], "temperature": 0, "max_tokens": max_tokens, "stream": False}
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
        for attempt in range(self.connection_retries + 1):
            try:
                response = self.sessions.client.post(self.url, json=body, headers=headers,
                                                     timeout=(self.connect_timeout, self.timeout))
                if response.status_code >= 400:
                    raise RuntimeError(f"Model service returned HTTP {response.status_code}; check endpoint, model and credentials.")
                result = response.json()
                break
            except requests.exceptions.ConnectionError as error:
                if attempt == self.connection_retries:
                    raise
                print(f"LLM {type(error).__name__}; reconnect {attempt+1}/{self.connection_retries} in 5s", flush=True)
                time.sleep(5)
        choice = result["choices"][0]
        return {"text": choice["message"]["content"], "usage": result.get("usage", {}),
                "finish_reason": choice.get("finish_reason")}
