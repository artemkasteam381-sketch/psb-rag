"""Рабочие точки входа Windows/Linux, SQLite A/D и реальный HTTP-клиент B."""

from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from test_verification import B, D, HERE, fixture, positive_review
from answer_generator import compact
from report_io import latest_d, write_json

A = Path(os.environ.get("BLOCK_A_DIR", HERE.parent / "block A")).resolve()
C = Path(os.environ.get("BLOCK_C_DIR", HERE.parent / "block C")).resolve()


@contextmanager
def server(respond):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            body = json.dumps(respond(payload), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = Thread(target=lambda: httpd.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}", calls
        finally:
            httpd.shutdown()
            thread.join(timeout=2)


def envelope(value):
    return {"model": "test", "done": True, "done_reason": "stop", "message": {"content": compact(value)}}


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="Проект RAG ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "app.py"), "--json", "--b-dir", str(B),
                               "--d-dir", str(D), "--data-dir", str(self.root / "reports"), *map(str, args)],
                              capture_output=True, encoding="utf-8", timeout=40, env=dict(os.environ, PYTHONIOENCODING="utf-8"))

    def test_file_from_d_demo_then_verify_with_real_http_protocol(self):
        draft = self.root / "Черновик D.json"
        answer = fixture()["draft"]
        def reply(payload):
            if "claims" in payload["format"]["properties"]:
                return envelope(answer)
            return envelope(positive_review(answer))
        with server(reply) as (url, calls):
            run = subprocess.run([sys.executable, str(D / "app.py"), "--demo", "rent", "--b-dir", str(B),
                "--base-url", url, "--output", str(draft)], capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = self.cli("--draft-file", draft, "--base-url", url, "--judge-model", "independent-test")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["verified_answer"], answer)
        self.assertEqual(report["state"], "passed")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["model"], "independent-test")
        self.assertFalse(calls[1]["stream"])
        self.assertEqual(calls[1]["options"]["temperature"], 0)
        self.assertEqual(json.loads(Path(report["output_file"]).read_text(encoding="utf-8"))["next_step"], "F")

    @unittest.skipUnless((A / "storage.py").is_file() and (C / "app.py").is_file(), "Полная цепочка требует A и C")
    def test_single_question_to_e_and_latest_failed_d_not_replaced_or_published(self):
        # D и C пишут собственные отчёты рядом с кодом; используем временную копию проекта.
        for name, src in (("block A", A), ("block B", B), ("block C", C), ("block D", D)):
            shutil.copytree(src, self.root / name, ignore=shutil.ignore_patterns("data", "__pycache__"))
        prompt = fixture()["input"]["question"]
        answer = fixture()["draft"]
        def reply(payload):
            fields = payload["format"]["properties"]
            if "standalone_question" in fields:
                return envelope({"status": "ready_for_retrieval", "relation_to_history": "new_task",
                    "standalone_question": prompt, "subquestions": [prompt], "search_queries": ["арендная плата"],
                    "facts": [], "missing_information": [], "clarifying_question": None})
            if "claims" in fields:
                return envelope(answer)
            return envelope(positive_review(answer))

        db = self.root / "чат.sqlite3"
        paths = ["--a-dir", self.root / "block A", "--b-dir", self.root / "block B", "--c-dir", self.root / "block C",
                 "--d-dir", self.root / "block D", "--db", db]
        with server(reply) as (url, calls):
            result = self.cli(*paths, "--base-url", url, "--question", prompt, "--model", "test",
                              "--manual-file", self.root / "block C/examples/rent_retrieval.json")
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            report = json.loads(result.stdout)
            self.assertEqual(report["next_step"], "F")
            self.assertEqual(len(calls), 3)
            again = self.cli(*paths, "--from-last-d", "--conversation", report["conversation_id"], "--base-url", url)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(len(calls), 4)
            with closing(sqlite3.connect(db)) as connection, connection:
                self.assertEqual(connection.execute("SELECT role,content FROM messages").fetchall(), [("user", prompt)])
                row = connection.execute("SELECT conversation_id,source_message_id,request_id,report_json FROM block_d_runs").fetchone()
                failed = json.loads(row[-1])
                failed.update(state="generation_error", draft=None, error="Ollama offline")
                connection.execute("INSERT INTO block_d_runs VALUES(?,?,?,?,?,?)", ("newer", *row[:3], failed["state"], compact(failed)))
            result = self.cli(*paths, "--from-last-d", "--base-url", url)
            self.assertEqual(json.loads(result.stdout)["state"], "upstream_not_ready")
            self.assertEqual(len(calls), 4)

    def test_latest_file_and_db_precedence_with_conversation_filter(self):
        d = fixture()
        files = self.root / "drafts"
        db = self.root / "chat.sqlite3"
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute("CREATE TABLE block_d_runs (conversation_id, report_json)")
            connection.execute("INSERT INTO block_d_runs VALUES(?,?)", (d["conversation_id"], compact(d)))
        later = dict(d, created_at="2030-01-01T00:00:00+00:00", state="input_error", conversation_id="other")
        write_json(files / "latest.json", later)
        self.assertEqual(latest_d(db, files)[0]["state"], "input_error")
        self.assertEqual(latest_d(db, files, d["conversation_id"])[0]["state"], "draft_ready")
        self.assertEqual(latest_d(db, files, db_only=True)[0]["state"], "draft_ready")

    def test_manual_round_trip_without_ollama_and_source_overwrite_protection(self):
        form, source = self.root / "form.json", self.root / "draft.json"
        write_json(source, fixture())
        first = self.cli("--draft-file", source, "--semantic", "manual", "--review-form", form)
        self.assertEqual(first.returncode, 2)
        packet = json.loads(form.read_text(encoding="utf-8"))
        packet["review"] = positive_review(packet["draft"])
        write_json(form, packet)
        second = self.cli("--draft-file", source, "--review-file", form)
        self.assertEqual(second.returncode, 0, second.stderr)
        original = source.read_bytes()
        invalid = self.cli("--draft-file", source, "--output", source)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertEqual(source.read_bytes(), original)

    def test_reviewer_truncation_is_technical_and_never_regenerates_d(self):
        with server(lambda payload: dict(envelope({}), done_reason="length")) as (url, calls):
            res = self.cli("--demo", "rent", "--repair", "--base-url", url)
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual(json.loads(res.stdout)["state"], "checker_error")
        self.assertEqual(len(calls), 1)

    def test_benchmark_separates_errors_from_rejections(self):
        target = self.root / "qa.json"
        with server(lambda payload: envelope({})) as (url, calls):
            result = subprocess.run([sys.executable, str(HERE / "check_examples.py"), "--b-dir", str(B), "--d-dir", str(D),
                                     "--base-url", url, "--output", str(target)], capture_output=True, timeout=50)
        self.assertEqual(result.returncode, 1, result.stderr)
        summary = json.loads(target.read_text(encoding="utf-8"))["summary"]
        self.assertEqual(summary["valid_examples"], 4)
        self.assertEqual(summary["invalid_examples"], 8)
        self.assertEqual(summary["incorrectly_accepted"], 0)
        self.assertEqual(summary["incorrectly_rejected"], 0)
        self.assertEqual(summary["technical_errors"], 8)
        self.assertEqual(len(calls), 8)
