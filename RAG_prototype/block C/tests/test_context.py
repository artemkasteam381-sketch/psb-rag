"""Тесты C; Ollama в интеграционных проверках заменяется явным HTTP-стендом."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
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

from app import demo_request
from context_builder import ContextSettings, canonical_chunk, payload_size, prepare_context
from export_fragments import convert_documents, manual_selection
from retrievers import FunctionRetriever, ManualRetriever


HERE = Path(__file__).resolve().parents[1]
A_DIR = Path(os.environ.get("BLOCK_A_DIR", str(HERE.parent / "block A")))
B_DIR = Path(os.environ.get("BLOCK_B_DIR", str(HERE.parent / "block B")))


def chunk(identifier, text="Условие источника.", *, required=None, version="v1"):
    return {"id": identifier, "document": "Учебный документ", "section": "1", "text": text,
            "metadata": {"document_id": "doc", "version_id": version}, "required_ids": required or []}


class Retriever:
    description = {"mode": "test_only"}

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def retrieve(self, query, *, top_k):
        self.calls.append(query)
        value = (self.responses[query] if isinstance(self.responses, dict) and "hits" not in self.responses
                 else self.responses)
        if isinstance(value, Exception):
            raise value
        return value


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.prepared, self.b = demo_request("rent")
        self.b["analysis"]["standalone_question"] = "q0"
        self.b["analysis"]["search_queries"] = ["q0"]

    def test_selected_text_and_ids_are_identical_for_generator_and_validator(self):
        source = chunk("one", text="  Точная цитата\nс исходными пробелами.  ")
        report = prepare_context(self.prepared, self.b, Retriever([source]))
        self.assertEqual(report["state"], "ready")
        self.assertIs(report["source_fragments"], report["generator_input"]["source_fragments"])
        self.assertEqual(report["source_fragments"][0]["text"], source["text"])
        self.assertEqual(json.loads(report["generator_input_json"]), report["generator_input"])
        self.assertEqual(report["source_manifest"][0]["text_sha256"], hashlib.sha256(source["text"].encode()).hexdigest())
        self.assertEqual(len(report["generator_input_json"].encode()), report["budget"]["input_bound"])

    def test_multiple_queries_are_interleaved_and_repeated_ids_removed(self):
        self.b["analysis"]["search_queries"] = ["q1", "q2"]
        backend = Retriever({"q0": [chunk("a"), chunk("b")], "q1": [chunk("c"), chunk("a")],
                             "q2": [chunk("e"), chunk("f")]})
        report = prepare_context(self.prepared, self.b, backend, ContextSettings(max_fragments=3))
        self.assertEqual(report["selected_ids"], ["a", "c", "e"])
        self.assertEqual(report["duplicate_occurrences"], 1)

    def test_conflicting_id_is_error_instead_of_silent_replacement(self):
        report = prepare_context(self.prepared, self.b, Retriever([chunk("same"), chunk("same", "Другой текст")]))
        self.assertEqual(report["state"], "retrieval_error")
        self.assertIsNone(report["generator_input"])
        self.assertEqual(report["source_fragments"], [])

    def test_different_versions_are_not_collapsed_or_discarded(self):
        backend = Retriever([chunk("old", version="2023-expired"), chunk("new", version="2025")])
        report = prepare_context(self.prepared, self.b, backend)
        self.assertEqual(report["selected_ids"], ["old", "new"])
        self.assertEqual([item["version_id"] for item in report["source_manifest"]], ["2023-expired", "2025"])

    def test_full_linked_group_is_kept_and_missing_context_is_not_ignored(self):
        hit = chunk("main", required=["exception", "definition"])
        backend = Retriever({"hits": [hit], "context_chunks": [chunk("exception"), chunk("definition")]})
        report = prepare_context(self.prepared, self.b, backend)
        self.assertEqual(set(report["selected_ids"]), {"main", "exception", "definition"})
        missing = prepare_context(self.prepared, self.b, Retriever([hit]))
        self.assertEqual(missing["state"], "incomplete_context")
        self.assertEqual(missing["source_fragments"], [])

    def test_group_is_not_cut_in_half_to_fit_budget(self):
        hit = chunk("main", "x" * 3200, required=["exception"])
        backend = Retriever({"hits": [hit], "context_chunks": [chunk("exception", "y" * 3200)]})
        report = prepare_context(self.prepared, self.b, backend)
        self.assertEqual(report["state"], "context_budget_exceeded")
        self.assertEqual(report["source_fragments"], [])

    def test_smaller_group_can_follow_a_large_excluded_group(self):
        report = prepare_context(self.prepared, self.b, Retriever([chunk("large", "x" * 9000), chunk("small")]))
        self.assertEqual(report["state"], "ready")
        self.assertEqual(report["selected_ids"], ["small"])
        self.assertTrue(report["omitted_groups"])
        self.assertLessEqual(report["budget"]["total_bound"], 8192)

    def test_empty_result_and_backend_failure_are_distinct(self):
        empty = prepare_context(self.prepared, self.b, Retriever([]))
        failed = prepare_context(self.prepared, self.b, Retriever(RuntimeError("search failed")))
        self.assertEqual(empty["state"], "retrieval_empty")
        self.assertEqual(failed["state"], "retrieval_error")
        self.assertNotEqual(empty["error"], failed["error"])

    def test_one_failed_query_invalidates_partial_retrieval(self):
        self.b["analysis"]["search_queries"] = ["q1"]
        report = prepare_context(self.prepared, self.b, Retriever({"q0": [chunk("a")], "q1": RuntimeError("bad")}))
        self.assertEqual(report["state"], "retrieval_error")
        self.assertEqual(report["source_fragments"], [])

    def test_b_failure_clarification_and_request_mismatch_never_call_search(self):
        variants = [(dict(self.b, state="ollama_error"), "upstream_error"),
                    (dict(self.b, request_id="other"), "input_error")]
        clarify = deepcopy(self.b)
        clarify["analysis"]["status"] = "needs_clarification"
        clarify["analysis"]["clarifying_question"] = "Какой договор?"
        variants.append((clarify, "needs_clarification"))
        for report_b, expected in variants:
            with self.subTest(expected=expected):
                backend = Retriever([])
                report = prepare_context(self.prepared, report_b, backend)
                self.assertEqual(report["state"], expected)
                self.assertEqual(backend.calls, [])

    def test_history_and_reserves_count_toward_budget_before_search(self):
        self.prepared["history"] = [{"id": "old", "role": "user", "content": "я" * 5000}]
        backend = Retriever([chunk("a")])
        report = prepare_context(self.prepared, self.b, backend)
        self.assertEqual(report["state"], "input_too_long")
        self.assertEqual(backend.calls, [])

    def test_invalid_chunk_and_unsupported_numeric_metadata_are_errors(self):
        cases = [dict(chunk("a"), text="  "), dict(chunk("a"), metadata={"score": float("nan")})]
        for value in cases:
            with self.subTest(value=value):
                self.assertEqual(prepare_context(self.prepared, self.b, Retriever([value]))["state"], "retrieval_error")

    def test_unknown_version_is_visible_and_sources_stay_unmodified(self):
        source = chunk("a")
        source["metadata"] = {}
        original = deepcopy(source)
        report = prepare_context(self.prepared, self.b, Retriever([source]))
        self.assertTrue(report["warnings"])
        report["source_fragments"][0]["text"] = "changed downstream"
        self.assertEqual(source, original)

    def test_dependency_cycles_terminate_and_order_is_not_identity(self):
        values = [chunk("a", required=["b", "c"]), chunk("a", required=["c", "b"]),
                  chunk("b", required=["a"]), chunk("c")]
        report = prepare_context(self.prepared, self.b, Retriever(values))
        self.assertEqual(report["state"], "ready")
        self.assertEqual(len(report["selected_ids"]), 3)

    def test_real_manual_fixtures_fit_with_full_context(self):
        for name, window, count in [("rent", 8192, 2), ("editions", 16384, 3)]:
            prepared, b_report = demo_request(name)
            backend = ManualRetriever(HERE / "examples" / (name + "_retrieval.json"))
            report = prepare_context(prepared, b_report, backend, ContextSettings(context_window=window))
            self.assertEqual(report["state"], "ready")
            self.assertEqual(len(report["source_fragments"]), count)
            self.assertEqual(report["omitted_groups"], [])


class AdapterAndExportTests(unittest.TestCase):
    def test_python_adapter_loads_with_spaces_and_receives_top_k(self):
        with tempfile.TemporaryDirectory(prefix="friend project ") as directory:
            path = Path(directory) / "my adapter.py"
            path.write_text('from dataclasses import dataclass\n@dataclass\nclass Dummy:\n    value: str\ndef retrieve(query, *, top_k=5):\n    return [{"id": query, "document": "doc", "section": "1", "text": str(top_k)}]\n', encoding="utf-8")
            backend = FunctionRetriever(str(path) + ":retrieve")
            self.assertEqual(backend.retrieve("question", top_k=3)[0]["text"], "3")

    def test_parser_export_retains_full_node_and_ancestor(self):
        document = {"metadata": {"document_id": "doc", "file": "regulation.txt", "title": "Регламент"},
                    "original_text": "исходный текст", "chunks": [
                        {"id": "root", "node_id": "root-node", "reference": "Преамбула", "text": "Определение"},
                        {"id": "p1", "node_id": "part", "reference": "Раздел 1", "text": "Правило",
                         "ancestor_ids": ["root-node"], "requires_full_node_context": True},
                        {"id": "p2", "node_id": "part", "reference": "Раздел 1", "text": "Исключение",
                         "ancestor_ids": ["root-node"], "requires_full_node_context": True}]}
        catalog = convert_documents([document])
        selected = manual_selection(catalog, ["p1"])
        self.assertEqual(set(catalog["p1"]["required_ids"]), {"root", "p2"})
        self.assertEqual({item["id"] for item in selected["context_chunks"]}, {"root", "p2"})
        self.assertTrue(catalog["p1"]["metadata"]["version_id"].startswith("sha256:"))


@contextmanager
def ollama_stub(result):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            response = {"done": True, "done_reason": "stop", "model": "test-only",
                        "message": {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response, ensure_ascii=False).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def b_result():
    return {"status": "ready_for_retrieval", "relation_to_history": "new_task",
            "standalone_question": "Какова арендная плата по договору А-08/2024?",
            "subquestions": ["Какова арендная плата?"], "search_queries": ["Арендная плата А-08/2024"],
            "facts": [], "missing_information": [], "clarifying_question": None}


@unittest.skipUnless((A_DIR / "app.py").is_file() and (B_DIR / "app.py").is_file(), "Нужны соседние A и B либо BLOCK_A_DIR/BLOCK_B_DIR")
class IntegrationTests(unittest.TestCase):
    def command(self, db, output):
        return [sys.executable, str(HERE / "app.py"), "--a-dir", str(A_DIR), "--b-dir", str(B_DIR),
                "--db", str(db), "--manual-file", str(HERE / "examples/rent_retrieval.json"), "--output", str(output)]

    def test_real_a_b_c_code_and_reusing_last_b_without_live_server(self):
        with tempfile.TemporaryDirectory() as directory:
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "context.json"
            command = self.command(db, output)
            with ollama_stub(b_result()) as (url, calls):
                subprocess.run([*command, "--question", "Какова арендная плата по договору А-08/2024?", "--base-url", url],
                               text=True, capture_output=True, check=True)
                self.assertEqual(len(calls), 1)
            first = json.loads(output.read_text(encoding="utf-8"))
            # После закрытия HTTP-стенда повтор C обязан работать из сохранённого B.
            subprocess.run([*command, "--from-last-b"], text=True, capture_output=True, check=True)
            second = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(first["generator_input_json"], second["generator_input_json"])
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_b_runs").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_c_runs").fetchone()[0], 2)

    def test_retry_reuses_successful_b_and_does_not_duplicate_question(self):
        with tempfile.TemporaryDirectory() as directory, ollama_stub(b_result()) as (url, calls):
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "context.json"
            subprocess.run([*self.command(db, output), "--base-url", url],
                           input="Какова арендная плата по договору А-08/2024?\n/retry\n/exit\n",
                           text=True, capture_output=True, check=True)
            self.assertEqual(len(calls), 1)
            with sqlite3.connect(db) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_b_runs").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM block_c_runs").fetchone()[0], 2)

    def test_clarification_is_published_but_c_does_not_retrieve(self):
        result = b_result()
        result.update(status="needs_clarification", search_queries=[], clarifying_question="Какой договор имеется в виду?",
                      missing_information=[{"item": "Договор", "reason": "Неясная отсылка", "blocking": True}])
        with tempfile.TemporaryDirectory() as directory, ollama_stub(result) as (url, calls):
            db, output = Path(directory) / "chat.sqlite3", Path(directory) / "context.json"
            subprocess.run([*self.command(db, output), "--question", "Этот договор?", "--base-url", url],
                           text=True, capture_output=True, check=True)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["state"], "needs_clarification")
            self.assertEqual(report["retrieval_calls"], [])
            self.assertIsNone(report["generator_input"])
            with sqlite3.connect(db) as connection:
                messages = connection.execute("SELECT role, content FROM messages ORDER BY seq").fetchall()
            self.assertEqual(messages[-1], ("assistant", result["clarifying_question"]))


if __name__ == "__main__":
    unittest.main()
