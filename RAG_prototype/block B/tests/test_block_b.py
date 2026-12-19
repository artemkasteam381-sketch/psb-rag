"""Проверки кода без GPU: ответы HTTP-сервера здесь намеренно искусственные.

Реальные ответы Qwen проверяются отдельно через check_examples.py.
"""

from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from threading import Thread
import unittest

from analysis_schema import AnalysisValidationError, validate_analysis
from check_examples import CASES, make_prepared
from ollama_client import OllamaClient, Settings
from question_analyzer import analyze_request, build_messages, input_size_bound, prepare_model_input


PROJECT = Path(__file__).resolve().parents[1]
A_DIR = Path(os.environ.get("BLOCK_A_DIR", str(PROJECT.parent / "block A")))


def valid_result(**changes):
    result = {"status": "ready_for_retrieval", "relation_to_history": "new_task",
              "standalone_question": "В каких случаях требуется одобрение договора?",
              "subquestions": ["В каких случаях требуется одобрение договора?"],
              "search_queries": ["Порядок и условия одобрения договора"],
              "facts": [], "missing_information": [], "clarifying_question": None}
    result.update(changes)
    return result


def envelope(content, **changes):
    result = {"model": "test-qwen", "done": True, "done_reason": "stop",
              "message": {"role": "assistant", "content": content}, "prompt_eval_count": 100, "eval_count": 30}
    result.update(changes)
    return result


@contextmanager
def fake_ollama(responses):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"models": [{"name": "test-qwen:latest", "digest": "test"}]}).encode())

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append({"path": self.path, "payload": data})
            index = len(calls) - 1
            if index >= len(responses):
                self.send_response(500)
                self.end_headers()
                return
            item = responses[index]
            item = item(data) if callable(item) else item
            status, body = item if isinstance(item, tuple) else (200, item)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body, ensure_ascii=False).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.prepared = make_prepared([("user", "Договор А-08/2024 заключён в августе 2024 года.")])

    def validate(self, result):
        return validate_analysis(json.dumps(result, ensure_ascii=False), self.prepared)

    def test_copied_fact_has_user_provenance_and_unverified_status(self):
        result = valid_result(facts=[{"field": "event_date", "value": "августе 2024 года",
                                    "source_kind": "user_text", "source_message_id": "m1",
                                    "quote": "в августе 2024 года"}])
        fact = self.validate(result)["facts"][0]
        self.assertEqual(fact["status"], "user_stated")
        self.assertEqual(fact["value"], "августе 2024 года")

    def test_invented_quote_value_and_message_id_are_rejected(self):
        fact = {"field": "contract_number", "value": "А-08/2024", "source_kind": "user_text",
                "source_message_id": "m1", "quote": "Договор А-08/2024"}
        for key, value in [("source_message_id", "fake"), ("quote", "Выдуманная цитата"),
                           ("value", "Б-01/2025")]:
            with self.subTest(key=key), self.assertRaises(AnalysisValidationError):
                self.validate(valid_result(facts=[dict(fact, **{key: value})]))

    def test_assistant_statement_cannot_be_evidence_of_user_fact(self):
        self.prepared = make_prepared([("assistant", "Контрагент — ООО «Альфа»."), ("user", "Проверь.")])
        with self.assertRaises(AnalysisValidationError):
            self.validate(valid_result(facts=[{"field": "counterparty", "value": "ООО «Альфа»",
                          "source_kind": "user_text", "source_message_id": "m1", "quote": "ООО «Альфа»"}]))

    def test_legacy_form_remains_a_separate_supported_source(self):
        self.prepared["explicit_context"] = {"counterparty": {"raw": "ООО «Бета»", "source_kind": "user_form",
                                                               "source_message_id": "m1"}}
        fact = {"field": "counterparty", "value": "ООО «Бета»", "quote": "ООО «Бета»",
                "source_message_id": "m1", "source_kind": "user_form"}
        self.assertEqual(self.validate(valid_result(facts=[fact]))["facts"][0]["source_kind"], "user_form")

    def test_schema_and_cross_field_status_rules(self):
        invalid = [valid_result(answer="готовый ответ"), valid_result(search_queries=[]),
                   valid_result(clarifying_question="Уточните дату"),
                   valid_result(missing_information=[{"item": "Дата", "reason": "Неясно", "blocking": True}]),
                   valid_result(status="needs_clarification"),
                   valid_result(missing_information=[{"item": "Дата", "reason": "Неясно", "blocking": 1}])]
        for result in invalid:
            with self.subTest(result=result), self.assertRaises(AnalysisValidationError):
                self.validate(result)

    def test_duplicate_keys_and_trailing_text_rejected(self):
        for raw in ['{"status":"a","status":"b"}', json.dumps(valid_result()) + " extra", "NaN"]:
            with self.subTest(raw=raw), self.assertRaises(AnalysisValidationError):
                validate_analysis(raw, self.prepared)

    def test_clarification_requires_a_real_blocking_gap(self):
        result = valid_result(status="needs_clarification", search_queries=[],
                              missing_information=[{"item": "Какой договор", "reason": "Указаны два", "blocking": True}],
                              clarifying_question="Какой из двух договоров имеется в виду?")
        self.assertEqual(self.validate(result)["status"], "needs_clarification")


class ApiAndAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.prepared = make_prepared(CASES["general"]["turns"])

    def test_real_http_request_has_schema_options_and_input_once(self):
        with fake_ollama([envelope(json.dumps(valid_result()))]) as (url, calls):
            config = Settings(model="test-qwen", base_url=url)
            report = analyze_request(self.prepared, config)
        self.assertEqual(report["state"], "ok")
        payload = calls[0]["payload"]
        self.assertEqual(calls[0]["path"], "/api/chat")
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertEqual(payload["format"]["type"], "object")
        self.assertEqual(payload["options"]["temperature"], 0)
        data = json.loads(payload["messages"][1]["content"])
        self.assertEqual(len(data["messages"]), 1)
        self.assertEqual(data["messages"][0]["content"], self.prepared["current_message"]["content"])

    def test_invalid_result_gets_one_repair_with_same_original_messages(self):
        with fake_ollama([envelope("{}"), envelope(json.dumps(valid_result()))]) as (url, calls):
            report = analyze_request(self.prepared, Settings(base_url=url))
        self.assertEqual(report["state"], "ok")
        self.assertEqual(len(calls), 2)
        first, second = [json.loads(call["payload"]["messages"][1]["content"]) for call in calls]
        self.assertEqual(first["messages"], second["messages"])
        self.assertIn("previous_validation_error", second)
        self.assertIn("validation_error", report["attempts"][0])

    def test_invalid_twice_stops_with_validation_failed(self):
        with fake_ollama([envelope("{}"), envelope("{}")]) as (url, calls):
            report = analyze_request(self.prepared, Settings(base_url=url))
        self.assertEqual(report["state"], "validation_failed")
        self.assertIsNone(report["analysis"])
        self.assertEqual(len(calls), 2)

    def test_http_error_and_truncation_are_not_missing_information(self):
        cases = [((404, {"error": "model not found"}), "ollama_error"),
                 (envelope("{}", done_reason="length"), "generation_truncated"),
                 (envelope("{}", done=False), "ollama_error")]
        for response, expected in cases:
            with self.subTest(expected=expected), fake_ollama([response]) as (url, calls):
                report = analyze_request(self.prepared, Settings(base_url=url))
                self.assertEqual(report["state"], expected)
                self.assertEqual(len(calls), 1)
                self.assertIsNone(report["analysis"])

    def test_model_check_does_not_generate(self):
        with fake_ollama([]) as (url, calls):
            result = OllamaClient(Settings(model="test-qwen", base_url=url)).check()
        self.assertTrue(result["installed"])
        self.assertEqual(calls, [])

    def test_large_input_is_refused_before_http_without_silent_truncation(self):
        self.prepared["current_message"]["content"] = "я" * 10000
        with fake_ollama([]) as (url, calls):
            report = analyze_request(self.prepared, Settings(base_url=url))
        self.assertEqual(report["state"], "input_too_long")
        self.assertEqual(calls, [])

    def test_repeated_current_message_id_rejected_before_http(self):
        self.prepared["history"] = [deepcopy(self.prepared["current_message"])]
        with self.assertRaises(ValueError):
            prepare_model_input(self.prepared)

    def test_examples_fit_default_size_guard(self):
        for name, example in CASES.items():
            with self.subTest(name=name):
                messages = build_messages(prepare_model_input(make_prepared(example["turns"])))
                self.assertLessEqual(input_size_bound(messages, 1536), 8192)


@unittest.skipUnless((A_DIR / "app.py").is_file(), "Для интеграции положи block A рядом либо задай BLOCK_A_DIR")
class IntegrationTests(unittest.TestCase):
    def test_cli_reuses_a_history_and_persists_clarification_separately_from_analysis(self):
        clarification = valid_result(status="needs_clarification", relation_to_history="continuation",
                                     search_queries=[], missing_information=[{"item": "Договор", "reason": "Неясно какой", "blocking": True}],
                                     clarifying_question="Какой договор имеется в виду?")
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "chat.sqlite3"
            subprocess.run([sys.executable, str(A_DIR / "app.py"), "--db", str(db)],
                           input="Обсуждаем согласование договора.\n/exit\n", text=True, capture_output=True, check=True)
            with sqlite3.connect(db) as connection:
                cid = connection.execute("SELECT id FROM conversations").fetchone()[0]
            with fake_ollama([envelope(json.dumps(clarification))]) as (url, calls):
                subprocess.run([sys.executable, str(PROJECT / "app.py"), "--a-dir", str(A_DIR), "--db", str(db),
                                "--conversation", cid, "--question", "А этот договор?", "--base-url", url],
                               text=True, capture_output=True, check=True)
            with sqlite3.connect(db) as connection:
                messages = connection.execute("SELECT role, content FROM messages ORDER BY seq").fetchall()
                report = json.loads(connection.execute("SELECT report_json FROM block_b_runs").fetchone()[0])
                self.assertEqual(connection.execute("SELECT count(*) FROM fact_updates").fetchone()[0], 0)
            self.assertEqual([role for role, _ in messages], ["user", "user", "assistant"])
            self.assertEqual(messages[-1][1], clarification["clarifying_question"])
            self.assertEqual(report["state"], "ok")
            sent = json.loads(calls[0]["payload"]["messages"][1]["content"])
            self.assertEqual([message["content"] for message in sent["messages"]],
                             ["Обсуждаем согласование договора.", "А этот договор?"])

    def test_retry_does_not_duplicate_user_question_or_publish_technical_error(self):
        with tempfile.TemporaryDirectory() as directory, fake_ollama([
            (503, {"error": "temporary error"}), envelope(json.dumps(valid_result()))
        ]) as (url, calls):
            db = Path(directory) / "chat.sqlite3"
            subprocess.run([sys.executable, str(PROJECT / "app.py"), "--a-dir", str(A_DIR), "--db", str(db),
                            "--base-url", url], input="Общий вопрос\n/retry\n/exit\n", text=True,
                           capture_output=True, check=True)
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 1)
                reports = connection.execute("SELECT request_id, state FROM block_b_runs ORDER BY rowid").fetchall()
            self.assertEqual([state for _, state in reports], ["ollama_error", "ok"])
            self.assertEqual(reports[0][0], reports[1][0])
            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
