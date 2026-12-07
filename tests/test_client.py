"""Transport policy checks with recorded model text; no network calls."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import requests

from cam_rag.client import ChatClient

ROOT = Path(__file__).resolve().parents[1]


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = json.loads((ROOT / "tests/fixtures/real_llama_parse_failures.json").read_text(encoding="utf-8"))
        cls.truncated = next(r["raw_response"] for r in rows if r["finish_reason"] == "length")
        cls.stopped = next(r["raw_response"] for r in rows if r["finish_reason"] == "stop")

    def response(self, text, finish_reason):
        middle = len(text) // 2
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
            *[{"choices": [{"delta": {"content": part}, "finish_reason": None}]}
              for part in (text[:middle], text[middle:])],
            {"choices": [{"delta": {}, "finish_reason": finish_reason}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}]
        lines = [b": keepalive", b"", *[b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") for c in chunks],
                 b"data: [DONE]"]
        return Mock(status_code=200, iter_lines=Mock(return_value=iter(lines)))

    def test_truncation_retries_once_with_penalty_and_counts_both_attempts(self):
        for schema in (None, {"type": "object"}):
            with self.subTest(schema=schema):
                client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
                session = client.sessions.client = Mock()
                session.post.side_effect = [self.response(self.truncated, "length"),
                                            self.response(self.stopped, "stop")]
                result = client.generate("unchanged prompt", 2048, schema)
                first, second = [c.kwargs["json"] for c in session.post.call_args_list]
                self.assertNotIn("frequency_penalty", first)
                self.assertEqual(second, {**first, "frequency_penalty": .2})
                self.assertEqual(result["request_count"], 2)
                self.assertEqual(result["usage"]["total_tokens"], 30)
                self.assertEqual(result["attempts"][0]["text"], self.truncated)
                self.assertEqual(result["text"], self.stopped)
                self.assertEqual(result["finish_reason"], "stop")

    def test_second_truncation_is_returned_without_third_request(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
        session = client.sessions.client = Mock()
        session.post.side_effect = [self.response(self.truncated, "length"),
                                   self.response(self.truncated, "length")]
        result = client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 2)
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["usage"]["completion_tokens"], 10)

    def test_disable_thinking_applies_to_original_and_retry_requests(self):
        client = ChatClient("http://127.0.0.1:18524/v1", "Qwen/Qwen3-8B", disable_thinking=True)
        session = client.sessions.client = Mock()
        session.post.side_effect = [self.response(self.truncated, "length"),
                                    self.response(self.stopped, "stop")]
        result = client.generate("unchanged prompt", 2048)
        self.assertEqual(result["request_count"], 2)
        for call in session.post.call_args_list:
            self.assertEqual(call.kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_normal_stop_does_not_retry(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
        session = client.sessions.client = Mock()
        session.post.return_value = self.response(self.stopped, "stop")
        result = client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 1)
        self.assertEqual(result["request_count"], 1)
        self.assertEqual(result["text"], self.stopped)
        self.assertEqual(result["usage"]["total_tokens"], 15)
        self.assertTrue(session.post.call_args.kwargs["stream"])
        self.assertTrue(session.post.call_args.kwargs["json"]["stream"])
        self.assertEqual(session.post.call_args.kwargs["json"]["stream_options"], {"include_usage": True})
        session.post.return_value.close.assert_called_once()

    def test_incomplete_stream_is_not_returned_as_a_success(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
        session = client.sessions.client = Mock()
        response = session.post.return_value = Mock(status_code=200)
        response.iter_lines.return_value = iter([b'data: {"choices":[{"delta":{"content":"partial"}}]}'])
        with self.assertRaisesRegex(RuntimeError, "without a completion finish_reason"):
            client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 1)
        response.close.assert_called_once()

    def test_stream_error_preserves_server_detail_and_does_not_retry(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
        session = client.sessions.client = Mock()
        response = session.post.return_value = Mock(status_code=200)
        response.iter_lines.return_value = iter([b'data: {"error":{"message":"stream rejection"}}'])
        with self.assertRaisesRegex(RuntimeError, "stream rejection"):
            client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 1)
        response.close.assert_called_once()

    def test_connection_failure_stops_without_truncation_retry(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture", connection_retries=0)
        session = client.sessions.client = Mock()
        session.post.side_effect = requests.ConnectionError("offline connection failure")
        with self.assertRaises(requests.ConnectionError):
            client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 1)

    def test_http_error_preserves_server_detail_and_does_not_retry(self):
        client = ChatClient("http://127.0.0.1:18523/v1", "offline-fixture")
        session = client.sessions.client = Mock()
        session.post.return_value = Mock(status_code=400, text='{"error":{"message":"test rejection"}}')
        with self.assertRaisesRegex(RuntimeError, "attempt 1.*test rejection"):
            client.generate("unchanged prompt", 2048)
        self.assertEqual(session.post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
