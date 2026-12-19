"""Тесты кода; ответы Qwen здесь заменены искусственными HTTP-ответами.

Смысл реальных ответов проверяется через check_examples.py на установленной модели.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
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

from answer_generator import compact, generate_answer, system_message, validate_context
from answer_schema import AnswerValidationError, strict_json, validate_draft
from app import CASES, load_example
from runtime import load_http_client


HERE = Path(__file__).resolve().parents[1]
A_DIR = Path(os.environ.get("BLOCK_A_DIR", str(HERE.parent / "block A")))
B_DIR = Path(os.environ.get("BLOCK_B_DIR", str(HERE.parent / "block B")))
C_DIR = Path(os.environ.get("BLOCK_C_DIR", str(HERE.parent / "block C")))


def valid_answer(context=None):
    context = context or load_example("rent")
    source = context["source_fragments"][0]
    return {"status": "answered", "claims": [{
        "text": "Арендная плата составляет 450 000 рублей в месяц, включая НДС.",
        "citations": [{"chunk_id": source["id"],
                       "quote": "Арендная плата составляет 450 000 (четыреста пятьдесят тысяч) рублей в месяц, включая НДС."}],
    }, {"text": "Оплату вносят не позднее 5-го числа текущего месяца.", "citations": [{
        "chunk_id": source["id"], "quote": "Арендная плата вносится ежемесячно, не позднее 5-го числа текущего месяца."}]}],
            "missing_information": [], "clarifying_question": None}


@dataclass(frozen=True)
class TestSettings:
    model: str = "fake-test-model"
    base_url: str = "http://test.invalid"
    timeout: float = 1
    num_ctx: int = 8192
    num_predict: int = 1024
    think: str = "off"


class StubClient:
    def __init__(self, responses, settings=None):
        self.responses = iter(responses)
        self.settings = settings or TestSettings()
        self.calls = []

    def chat(self, messages, schema):
        self.calls.append(deepcopy(messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return {"done": True, "done_reason": "stop", "message": {"content": response},
                "model": self.settings.model, "prompt_eval_count": 50, "eval_count": 20}


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.context = load_example("rent")
        self.sources = self.context["source_fragments"]

    def validate(self, value):
        return validate_draft(json.dumps(value, ensure_ascii=False), self.sources)

    def test_full_answer_and_partial_answer_have_expected_status_contract(self):
        answer = valid_answer()
        self.assertEqual(self.validate(answer)["status"], "answered")
        answer.update(status="partial", missing_information=["Банковский счёт отсутствует в этих источниках."])
        self.assertEqual(self.validate(answer)["status"], "partial")

    def test_missing_context_and_clarification_have_no_claims(self):
        for status, question in [("insufficient_context", None), ("needs_clarification", "Какой договор имеется в виду?")]:
            answer = {"status": status, "claims": [], "missing_information": ["Недостаточно сведений"], "clarifying_question": question}
            self.assertEqual(self.validate(answer)["status"], status)

    def test_invented_id_and_nonliteral_quote_are_rejected(self):
        for key, value in [("chunk_id", "invented"), ("quote", "Арендная плата составляет 900 000 рублей.")]:
            answer = valid_answer()
            answer["claims"][0]["citations"][0][key] = value
            with self.subTest(key=key), self.assertRaises(AnswerValidationError):
                self.validate(answer)

    def test_bad_status_combinations_and_extra_fields_rejected(self):
        cases = []
        answer = valid_answer()
        cases.append(dict(answer, missing_information=["Неизвестная часть"]))
        cases.append(dict(answer, status="insufficient_context", missing_information=["Нет данных"]))
        cases.append(dict(answer, clarifying_question="Уточните"))
        cases.append(dict(answer, answer="Лишний текст"))
        empty_citation = deepcopy(answer)
        empty_citation["claims"][0]["citations"] = []
        cases.append(empty_citation)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(AnswerValidationError):
                self.validate(value)

    def test_markdown_duplicate_keys_nan_and_trailing_text_rejected(self):
        for raw in ['```json\n{}\n```', '{"status":"a","status":"b"}', 'NaN', json.dumps(valid_answer()) + " extra"]:
            with self.subTest(raw=raw), self.assertRaises(AnswerValidationError):
                validate_draft(raw, self.sources)


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.context = load_example("rent")

    def test_first_call_uses_exact_context_json_and_success_keeps_sources(self):
        original = deepcopy(self.context)
        client = StubClient([json.dumps(valid_answer(), ensure_ascii=False)])
        report = generate_answer(self.context, client)
        self.assertEqual(report["state"], "draft_ready")
        self.assertEqual(client.calls[0][1]["content"], self.context["generator_input_json"])
        self.assertEqual(report["source_fragments"], self.context["source_fragments"])
        self.assertEqual(self.context, original)
        self.assertEqual(report["checks"]["semantic_support"], "not_checked")

    def test_retry_changes_only_feedback_and_stops_after_two(self):
        client = StubClient(["{}", json.dumps(valid_answer())])
        report = generate_answer(self.context, client)
        self.assertEqual(report["state"], "draft_ready")
        self.assertEqual(len(client.calls), 2)
        first, second = [strict_json(messages[1]["content"]) for messages in client.calls]
        feedback = second.pop("validation_feedback")
        self.assertTrue(feedback)
        self.assertEqual(first, second)
        failed = generate_answer(self.context, StubClient(["{}", "{}"]))
        self.assertEqual(failed["state"], "validation_failed")
        self.assertIsNone(failed["draft"])
        self.assertEqual(len(failed["attempts"]), 2)

    def test_budget_is_recomputed_with_real_system_schema_and_output_reserve(self):
        report = generate_answer(self.context, StubClient([json.dumps(valid_answer())]))
        budget = report["budget"]
        self.assertGreater(budget["system_and_schema_bound"], self.context["settings"]["prompt_reserve"])
        self.assertEqual(budget["total_bound"], len(system_message().encode()) + len(self.context["generator_input_json"].encode()) + 1024 + 128)
        self.assertLessEqual(budget["total_bound"], budget["context_window"])

    def test_oversized_context_refused_before_http_without_truncation(self):
        context = deepcopy(self.context)
        context["generator_input"]["history"] = [{"role": "user", "content": "я" * 6000}]
        context["generator_input_json"] = compact(context["generator_input"])
        client = StubClient([])
        report = generate_answer(context, client)
        self.assertEqual(report["state"], "input_too_long")
        self.assertEqual(client.calls, [])

    def test_context_mismatch_and_changed_source_hash_refused_before_http(self):
        for change in ("serialized", "manifest", "duplicate_id"):
            context = deepcopy(self.context)
            if change == "serialized":
                context["generator_input_json"] = "{}"
            elif change == "manifest":
                context["source_manifest"][0]["text_sha256"] = "wrong"
            else:
                context["source_fragments"].append(deepcopy(context["source_fragments"][0]))
                context["generator_input"]["source_fragments"] = context["source_fragments"]
                context["generator_input_json"] = compact(context["generator_input"])
            client = StubClient([])
            with self.subTest(change=change):
                report = generate_answer(context, client)
                self.assertEqual(report["state"], "input_error")
                self.assertEqual(client.calls, [])

    def test_nonready_c_states_never_call_model(self):
        for state, expected in [("retrieval_empty", "no_context"), ("retrieval_error", "upstream_error"),
                                ("needs_clarification", "upstream_needs_clarification")]:
            context = dict(self.context, state=state, clarifying_question="Какой договор?")
            client = StubClient([])
            with self.subTest(state=state):
                self.assertEqual(generate_answer(context, client)["state"], expected)
                self.assertEqual(client.calls, [])

    def test_connection_failure_is_technical_error_without_second_attempt(self):
        client = StubClient([RuntimeError("Нет ответа от Ollama")])
        report = generate_answer(self.context, client)
        self.assertEqual(report["state"], "generation_error")
        self.assertEqual(len(client.calls), 1)
        self.assertIsNone(report["draft"])

    def test_literal_check_does_not_claim_semantic_verification(self):
        answer = valid_answer()
        answer["claims"][0]["text"] = "Арендная плата составляет 900 000 рублей."
        report = generate_answer(self.context, StubClient([json.dumps(answer)]))
        # Существующая цитата сама по себе не доказывает числовой вывод.
        self.assertEqual(report["checks"]["semantic_support"], "not_checked")
        self.assertEqual(report["state"], "draft_ready")

    def test_all_fixed_contexts_fit_their_declared_windows(self):
        for name in CASES:
            context = load_example(name)
            _, serialized = validate_context(context)
            total = len(system_message().encode()) + len(serialized.encode()) + context["settings"]["answer_reserve"] + 128
            with self.subTest(name=name):
                self.assertLessEqual(total, context["settings"]["context_window"])


@contextmanager
def ollama_server(response_factory):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            value = response_factory(payload)
            status, response = value if isinstance(value, tuple) else (200, value)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def envelope(answer, **changes):
    result = {"done": True, "done_reason": "stop", "model": "test-only",
              "message": {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}}
    result.update(changes)
    return result


@unittest.skipUnless((B_DIR / "ollama_client.py").is_file(), "Нужен клиент из соседней папки B либо BLOCK_B_DIR")
class HttpTests(unittest.TestCase):
    def test_real_http_client_sends_schema_and_expected_options(self):
        http = load_http_client(B_DIR)
        with ollama_server(lambda payload: envelope(valid_answer())) as (url, calls):
            report = generate_answer(load_example("rent"), http.OllamaClient(http.Settings(base_url=url, num_predict=1024)))
        self.assertEqual(report["state"], "draft_ready")
        payload = calls[0]
        self.assertFalse(payload["stream"])
        self.assertFalse(payload["think"])
        self.assertIn("claims", payload["format"]["properties"])
        self.assertEqual(payload["options"]["num_predict"], 1024)
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual([message["role"] for message in payload["messages"]], ["system", "user"])

    def test_http_error_and_truncated_generation_do_not_publish_draft(self):
        http = load_http_client(B_DIR)
        for response in [(404, {"error": "model missing"}), envelope({}, done_reason="length")]:
            with self.subTest(response=response), ollama_server(lambda payload: response) as (url, calls):
                report = generate_answer(load_example("rent"), http.OllamaClient(http.Settings(base_url=url, num_predict=1024)))
                self.assertEqual(report["state"], "generation_error")
                self.assertIsNone(report["draft"])
                self.assertEqual(len(calls), 1)


@unittest.skipUnless(all((directory / "app.py").is_file() for directory in (A_DIR, B_DIR, C_DIR)), "Нужны A/B/C либо BLOCK_A_DIR/BLOCK_B_DIR/BLOCK_C_DIR")
class IntegrationTests(unittest.TestCase):
    def command(self, db, output):
        return [sys.executable, str(HERE / "app.py"), "--a-dir", str(A_DIR), "--b-dir", str(B_DIR),
                "--c-dir", str(C_DIR), "--db", str(db), "--output", str(output)]

    @staticmethod
    def response(payload):
        if "standalone_question" in payload["format"]["properties"]:
            return envelope({"status": "ready_for_retrieval", "relation_to_history": "new_task",
                             "standalone_question": "Какова арендная плата по договору А-08/2024?",
                             "subquestions": ["Какова арендная плата?"], "search_queries": ["А-08/2024 арендная плата"],
                             "facts": [], "missing_information": [], "clarifying_question": None})
        return envelope(valid_answer())

    def test_full_pipeline_then_reuse_last_c_calls_only_d_and_keeps_drafts_out_of_history(self):
        with tempfile.TemporaryDirectory(prefix="RAG project ") as directory, ollama_server(self.response) as (url, calls):
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "draft.json"
            command = self.command(db, output)
            subprocess.run([*command, "--question", "Какова арендная плата по договору А-08/2024?", "--manual-file",
                            str(C_DIR / "examples/rent_retrieval.json"), "--base-url", url],
                           text=True, capture_output=True, check=True)
            first = strict_json(output.read_text(encoding="utf-8"))
            self.assertEqual(first["state"], "draft_ready")
            subprocess.run([*command, "--from-last-c", "--base-url", url], text=True, capture_output=True, check=True)
            self.assertEqual(len(calls), 3)  # B + D + только D.
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_b_runs").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_c_runs").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_d_runs").fetchone()[0], 2)

    def test_latest_failed_c_is_not_replaced_with_older_successful_context(self):
        with tempfile.TemporaryDirectory() as directory, ollama_server(self.response) as (url, calls):
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "draft.json"
            command = self.command(db, output)
            subprocess.run([*command, "--question", "Какова арендная плата по договору А-08/2024?", "--manual-file",
                            str(C_DIR / "examples/rent_retrieval.json"), "--base-url", url], text=True, capture_output=True, check=True)
            with sqlite3.connect(db) as connection:
                row = connection.execute("SELECT id, conversation_id, source_message_id, request_id, state, report_json FROM block_c_runs").fetchone()
                context = strict_json(row[-1])
                context.update(state="retrieval_error", error="backend unavailable")
                connection.execute("INSERT INTO block_c_runs VALUES (?, ?, ?, ?, ?, ?)",
                                   ("failed-c", row[1], row[2], row[3], "retrieval_error", json.dumps(context)))
            result = subprocess.run([*command, "--from-last-c", "--base-url", url], text=True, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(strict_json(output.read_text(encoding="utf-8"))["state"], "upstream_error")
            self.assertEqual(len(calls), 2)

    def test_d_model_clarification_remains_a_draft_until_e_f(self):
        answer = {"status": "needs_clarification", "claims": [], "missing_information": ["Нужен конкретный договор"],
                  "clarifying_question": "Какой договор имеется в виду?"}

        def response(payload):
            return self.response(payload) if "standalone_question" in payload["format"]["properties"] else envelope(answer)

        with tempfile.TemporaryDirectory() as directory, ollama_server(response) as (url, _):
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "draft.json"
            subprocess.run([*self.command(db, output), "--question", "Какова арендная плата?", "--manual-file",
                            str(C_DIR / "examples/rent_retrieval.json"), "--base-url", url], text=True, capture_output=True, check=True)
            self.assertEqual(strict_json(output.read_text(encoding="utf-8"))["draft"]["status"], "needs_clarification")
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM messages WHERE role='assistant'").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
