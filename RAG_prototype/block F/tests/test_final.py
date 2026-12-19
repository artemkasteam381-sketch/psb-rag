"""Проверки публикации, происхождения цитат и обычных входов A–F."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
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
from types import SimpleNamespace
import unittest


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from integration import demo_e, latest_e, load_dependencies, open_store

PATHS = {letter: Path(os.environ.get("BLOCK_" + letter + "_DIR", HERE.parent / ("block " + letter))).resolve()
         for letter in "ABCDE"}
CONFIG = SimpleNamespace(**{letter.lower() + "_dir": path for letter, path in PATHS.items()})
_, HTTP = load_dependencies(CONFIG)
from answer_generator import compact
from final_answer import make_final, render
from publication import publish, save_final
from report_io import write_json
from semantic import candidate_key
from verification import verify


def positive_review(answer):
    return {
        "claim_checks": [{"index": index, "verdict": "supported", "reason": "Условие дано в цитате.",
                          "evidence": [claim["citations"][0]]}
                         for index, claim in enumerate(answer["claims"], 1)],
        "coverage": {"verdict": "pass", "reason": "Все части вопроса рассмотрены.", "evidence": []},
        "status": {"verdict": "pass", "reason": "Статус согласован с контекстом.", "evidence": []}}


class Stub:
    settings = HTTP.Settings(model="test-model", num_ctx=32768, num_predict=2048)

    def __init__(self, answer):
        self.answer = answer

    def chat(self, messages, schema):
        return {"message": {"content": compact(self.answer)}}


def fixture(case="rent"):
    e, d = demo_e(case, CONFIG, HTTP)
    return e, d


@contextmanager
def server(respond):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            body = json.dumps(respond(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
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
    return {"model": "test-model", "done": True, "done_reason": "stop", "message": {"content": compact(value)}}


class FinalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="Проект F ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_four_statuses_keep_exact_claims_missing_information_and_sources(self):
        for case in ("rent", "partial", "insufficient", "ambiguous"):
            with self.subTest(case=case):
                e, d = fixture(case)
                result = make_final(e, draft=d)
                self.assertEqual(result["state"], "ready", result["issues"])
                self.assertEqual(result["answer"], e["verified_answer"])
                for claim in result["answer"]["claims"]:
                    self.assertIn(claim["text"], result["text"])
                    for citation in claim["citations"]:
                        self.assertIn(citation["quote"], result["text"])
                for missing in result["answer"]["missing_information"]:
                    self.assertIn(missing, result["text"])
                self.assertEqual({s["id"] for s in result["sources"]}, {s["id"] for s in d["source_fragments"]})
                self.assertEqual(result["checks"]["input_binding"], "d_and_e")

    def test_rejected_e_never_exposes_even_a_present_verified_answer(self):
        e, d = fixture("rejected")
        e["verified_answer"] = d["draft"]
        result = make_final(e)
        self.assertEqual(result["state"], "blocked")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("900 000", result["text"])
        self.assertNotIn("900 000", render(result, markdown=True))

    def test_tampered_answer_sources_manifest_or_review_fail_before_publication(self):
        for change in ("answer", "quote", "text", "title", "version", "hash", "review", "candidate", "attempt"):
            e, d = fixture()
            if change == "answer":
                e["verified_answer"]["claims"][0]["text"] = "Плата за другой договор составляет 450 000 рублей."
            elif change == "quote":
                e["verified_answer"]["claims"][0]["citations"][0]["quote"] = "несуществующая цитата"
            elif change == "text":
                e["source_fragments"][0]["text"] += " Изменено."
            elif change == "title":
                e["source_fragments"][0]["document"] = "Другой договор"
            elif change == "version":
                e["source_manifest"][0]["version_id"] = "другая редакция"
            elif change == "hash":
                e["source_manifest"][0]["text_sha256"] = "0" * 64
            elif change == "review":
                e["checks"][-1]["semantic"]["review"]["coverage"]["verdict"] = "uncertain"
            elif change == "candidate":
                e["checks"][-1]["candidate_sha256"] = "0" * 64
            else:
                e["generation_attempts"] = 2
            with self.subTest(change=change):
                final = make_final(e, draft=d)
                self.assertEqual(final["state"], "input_error", final)
                self.assertIsNone(final["answer"])

    def test_accepted_repair_is_the_displayed_answer_and_requires_its_own_review(self):
        _, d = fixture("rejected")
        _, good = fixture()
        d["settings"]["model"] = "test-model"
        report = verify(d, judge=Stub(positive_review(good["draft"])), repair_client=Stub(good["draft"]),
                        ledger_path=self.root / "repairs.sqlite3")
        final = make_final(report, draft=d)
        self.assertEqual(final["state"], "ready", final["issues"])
        self.assertIn("450 000", final["text"])
        self.assertNotIn("900 000", final["text"])
        self.assertEqual(final["checks"]["generation_attempts"], 2)

    def test_markdown_links_open_exact_utf8_snapshots_without_invented_sources(self):
        e, d = fixture()
        final = make_final(e, draft=d)
        save_final(final, self.root, history=False)
        markdown = Path(final["markdown_file"]).read_text(encoding="utf-8")
        self.assertIn("[1](sources/", markdown)
        for source in final["sources"]:
            self.assertEqual(Path(source["file"]).read_bytes(), source["text"].encode("utf-8"))
            self.assertIn(source["relative_path"], markdown)
        self.assertEqual(json.loads(Path(final["output_file"]).read_text(encoding="utf-8"))["answer"], e["verified_answer"])

    @unittest.skipUnless((PATHS["A"] / "storage.py").is_file(), "Нужен блок A")
    def test_atomic_idempotent_publication_and_conflicting_reply(self):
        e, _ = fixture()
        args = SimpleNamespace(**vars(CONFIG), db=self.root / "chat.sqlite3")
        store = open_store(args, create=True)
        conversation = store.create_conversation()
        from input_handler import handle_user_message
        prepared = handle_user_message(store, conversation, e["question"])
        e.update(conversation_id=conversation, request_id=prepared["request_id"], source_message_id=prepared["current_message"]["id"])
        final = make_final(e)
        # Одновременные публикации дают ровно одну реплику и одну квитанцию.
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: publish(deepcopy(final), store), range(2)))
        self.assertEqual({row["state"] for row in results}, {"saved", "already_saved"})
        history = store.get_history(conversation)
        self.assertEqual([row["role"] for row in history], ["user", "assistant"])
        self.assertEqual(history[-1]["content"], final["text"])
        with store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM block_f_publications").fetchone()[0], 1)
        other = deepcopy(final)
        other["publication_hash"] = "0" * 64
        self.assertEqual(publish(other, store)["state"], "conflict")
        self.assertEqual(store.get_history(conversation), history)

    @unittest.skipUnless((PATHS["A"] / "storage.py").is_file(), "Нужен блок A")
    def test_publication_rolls_back_message_if_receipt_fails_and_can_be_retried(self):
        e, _ = fixture()
        args = SimpleNamespace(**vars(CONFIG), db=self.root / "chat.sqlite3")
        store = open_store(args, create=True)
        conversation = store.create_conversation()
        from input_handler import handle_user_message
        from publication import init_publications
        p = handle_user_message(store, conversation, e["question"])
        e.update(conversation_id=conversation, request_id=p["request_id"], source_message_id=p["current_message"]["id"])
        final = make_final(e)
        init_publications(store)
        with store.connection() as db, db:
            db.execute("CREATE TRIGGER reject_receipt BEFORE INSERT ON block_f_publications BEGIN SELECT RAISE(ABORT,'test failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            publish(final, store)
        self.assertEqual(len(store.get_history(conversation)), 1)
        with store.connection() as db, db:
            db.execute("DROP TRIGGER reject_receipt")
        self.assertEqual(publish(final, store)["state"], "saved")

    @unittest.skipUnless((PATHS["A"] / "storage.py").is_file(), "Нужен блок A")
    def test_old_question_and_foreign_question_are_not_attached_to_current_history(self):
        e, _ = fixture()
        args = SimpleNamespace(**vars(CONFIG), db=self.root / "chat.sqlite3")
        store = open_store(args, create=True)
        conversation = store.create_conversation()
        from input_handler import handle_user_message
        first = handle_user_message(store, conversation, e["question"])
        e.update(conversation_id=conversation, request_id=first["request_id"], source_message_id=first["current_message"]["id"])
        final = make_final(e)
        handle_user_message(store, conversation, "Новый вопрос")
        self.assertEqual(publish(final, store)["state"], "conflict")
        e["source_message_id"] = "чужая реплика"
        self.assertEqual(publish(make_final(e), store)["state"], "not_saved")
        self.assertEqual([row["role"] for row in store.get_history(conversation)], ["user", "user"])

    def test_latest_failed_e_is_selected_and_conversation_filter_is_honoured(self):
        e, _ = fixture()
        write_json(self.root / "reviews" / "first.json", e)
        failed = dict(e, created_at="2030-01-01T00:00:00+00:00", state="checker_error",
                      verified_answer=None, conversation_id="other", issues=["Ollama offline"])
        write_json(self.root / "reviews" / "last.json", failed)
        args = SimpleNamespace(e_data_dir=self.root, db=None, conversation=None)
        self.assertEqual(latest_e(args)[0]["state"], "checker_error")
        args.conversation = e["conversation_id"]
        self.assertEqual(latest_e(args)[0]["state"], "passed")


class CliTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="Цепочка F ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def cli(self, *args, project=None, stdin=None):
        directories = {letter: project / ("block " + letter) for letter in "ABCDE"} if project else PATHS
        paths = []
        for letter, path in directories.items():
            paths.extend(["--" + letter.lower() + "-dir", str(path)])
        return subprocess.run([sys.executable, str(HERE / "app.py"), *paths,
                               "--data-dir", str(self.root / "finals"), "--e-data-dir", str(self.root / "checks"),
                               *map(str, args)], input=stdin, capture_output=True, encoding="utf-8", timeout=60,
                              env=dict(os.environ, PYTHONIOENCODING="utf-8"))

    def test_offline_demo_and_saved_report_do_not_call_ollama(self):
        e, d = fixture()
        e_path = self.root / "review E.json"
        d_path = self.root / "draft D.json"
        write_json(d_path, d)
        write_json(e_path, dict(e, origin=str(d_path)))
        with server(lambda payload: envelope({})) as (url, calls):
            demo = self.cli("--demo", "rent", "--base-url", url, "--json")
            saved = self.cli("--e-file", e_path, "--base-url", url, "--no-history", "--json")
        self.assertEqual(demo.returncode, 0, demo.stderr)
        self.assertEqual(saved.returncode, 0, saved.stderr)
        self.assertFalse(calls)
        self.assertTrue(json.loads(demo.stdout)["demo"])
        self.assertEqual(json.loads(saved.stdout)["checks"]["input_binding"], "d_and_e")
        source = self.cli("--e-file", e_path, "--no-history", "--source", "1")
        self.assertEqual(source.returncode, 0, source.stderr)
        self.assertIn(d["source_fragments"][0]["text"], source.stdout)

    def test_saved_e_with_alternate_c_serialization_remains_readable(self):
        _, d = fixture()
        from evidence import digest
        c = json.loads((PATHS["D"] / "examples/rent_context.json").read_text(encoding="utf-8"))
        c["generator_input_json"] = json.dumps(c["generator_input"], ensure_ascii=False, indent=2)
        c_path = self.root / "context C.json"
        write_json(c_path, c)
        d.update(context_sha256=digest(c["generator_input_json"]), source_context_file=str(c_path))
        report = verify(d, mode="manual", original_c=c, human_review={
            "candidate_sha256": candidate_key(d["input"], d["draft"]), "review": positive_review(d["draft"])})
        d_path = self.root / "draft.json"
        write_json(d_path, d)
        report["origin"] = str(d_path)
        e_path = self.root / "review.json"
        write_json(e_path, report)
        result = self.cli("--e-file", e_path, "--no-history", "--json")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(json.loads(result.stdout)["checks"]["input_binding"], "d_and_e")

    def test_saved_e_finds_its_d_after_rerun_and_detects_a_changed_answer(self):
        e, d = fixture()
        other = deepcopy(d)
        other["draft"]["claims"][0]["text"] = "Сведения об арендной плате приведены в разделе 3."
        other["attempts"][-1]["raw_response"] = compact(other["draft"])
        db = self.root / "drafts.sqlite3"
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute("CREATE TABLE block_d_runs(request_id,report_json)")
            for draft in (d, other):
                connection.execute("INSERT INTO block_d_runs VALUES(?,?)", (draft["request_id"], compact(draft)))
        e_path = self.root / "review.json"
        write_json(e_path, e)
        good = self.cli("--e-file", e_path, "--db", db, "--no-history", "--json")
        self.assertEqual(good.returncode, 0, good.stderr + good.stdout)
        self.assertEqual(json.loads(good.stdout)["checks"]["input_binding"], "d_and_e")
        e["verified_answer"]["claims"][0]["text"] = "Плата по третьему договору равна 450 000 рублей."
        write_json(e_path, e)
        bad = self.cli("--e-file", e_path, "--db", db, "--no-history", "--json")
        self.assertEqual(bad.returncode, 1, bad.stderr + bad.stdout)
        self.assertEqual(json.loads(bad.stdout)["state"], "input_error")

    @unittest.skipUnless(all((PATHS[k] / "app.py").is_file() for k in "ABCDE"), "Нужны все блоки A–E")
    def test_full_chain_publishes_once_and_followup_receives_the_final_answer(self):
        project = self.root / "Проект с пробелами"
        for letter, source in PATHS.items():
            shutil.copytree(source, project / ("block " + letter), ignore=shutil.ignore_patterns("data", "__pycache__"))
        _, draft = fixture()
        question, answer = draft["input"]["question"], draft["draft"]

        def reply(payload):
            properties = payload["format"]["properties"]
            if "standalone_question" in properties:
                return envelope({"status": "ready_for_retrieval", "relation_to_history": "continuation",
                    "standalone_question": question, "subquestions": [question], "search_queries": ["арендная плата"],
                    "facts": [], "missing_information": [], "clarifying_question": None})
            if "claims" in properties:
                return envelope(answer)
            return envelope(positive_review(answer))

        db = self.root / "диалоги.sqlite3"
        options = ["--db", db, "--model", "test-model", "--num-ctx", "32768", "--b-num-ctx", "32768",
                   "--manual-file", project / "block C/examples/rent_retrieval.json", "--json"]
        with server(reply) as (url, calls):
            first = self.cli(*options, "--question", question, "--base-url", url, project=project)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            final = json.loads(first.stdout)
            self.assertEqual(final["publication"]["state"], "saved")
            self.assertEqual(len(calls), 3)
            repeat = self.cli("--e-file", final["e_origin"], "--db", db, "--base-url", url, "--json", project=project)
            self.assertEqual(repeat.returncode, 0, repeat.stderr + repeat.stdout)
            self.assertEqual(json.loads(repeat.stdout)["publication"]["state"], "already_saved")
            self.assertEqual(len(calls), 3)
            second = self.cli(*options, "--question", "А до какого числа платить?", "--conversation", final["conversation_id"],
                              "--base-url", url, project=project)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            followup_input = json.loads(calls[3]["messages"][1]["content"])
            self.assertEqual([m["role"] for m in followup_input["messages"]], ["user", "assistant", "user"])
            self.assertEqual(followup_input["messages"][1]["content"], final["text"])
            self.assertEqual(len(calls), 6)
        with closing(sqlite3.connect(db)) as connection:
            self.assertEqual(connection.execute("SELECT role FROM messages ORDER BY seq").fetchall(),
                             [("user",), ("assistant",), ("user",), ("assistant",)])

    @unittest.skipUnless(all((PATHS[k] / "app.py").is_file() for k in "ABCDE"), "Нужны все блоки A–E")
    def test_clarification_and_reviewer_error_do_not_publish_unchecked_answers(self):
        project = self.root / "Проект"
        for letter, source in PATHS.items():
            shutil.copytree(source, project / ("block " + letter), ignore=shutil.ignore_patterns("data", "__pycache__"))
        _, draft = fixture()
        question, answer = draft["input"]["question"], draft["draft"]
        clarify = "Уточните номер договора."
        need_clarification = True

        def reply(payload):
            fields = payload["format"]["properties"]
            if "standalone_question" in fields:
                analysis = {"status": "ready_for_retrieval", "relation_to_history": "new_task",
                    "standalone_question": question, "subquestions": [question], "search_queries": [question],
                    "facts": [], "missing_information": [], "clarifying_question": None}
                if need_clarification:
                    analysis.update(status="needs_clarification", search_queries=[], clarifying_question=clarify,
                                    missing_information=[{"item": "Номер договора", "reason": "Нужен выбор договора.", "blocking": True}])
                return envelope(analysis)
            return envelope(answer if "claims" in fields else {})

        db = self.root / "history.sqlite3"
        options = ["--db", db, "--model", "test-model", "--num-ctx", "32768", "--b-num-ctx", "32768",
                   "--manual-file", project / "block C/examples/rent_retrieval.json", "--question", question, "--json"]
        with server(reply) as (url, calls):
            first = self.cli(*options, "--base-url", url, project=project)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            final = json.loads(first.stdout)
            self.assertEqual(final["state"], "clarification")
            self.assertEqual(final["text"], clarify)
            self.assertEqual(len(calls), 1)
            need_clarification = False
            second = self.cli(*options, "--base-url", url, project=project)
            self.assertEqual(second.returncode, 1, second.stderr + second.stdout)
            self.assertEqual(json.loads(second.stdout)["e_state"], "checker_error")
            self.assertIsNone(json.loads(second.stdout)["answer"])
            self.assertEqual(len(calls), 4)
        with closing(sqlite3.connect(db)) as connection:
            self.assertEqual(connection.execute("SELECT content FROM messages WHERE role='assistant'").fetchall(), [(clarify,)])

    def test_unpassed_last_e_produces_service_message_without_generation(self):
        e, _ = fixture()
        write_json(self.root / "checks/reviews/old.json", e)
        bad = dict(e, state="checker_error", created_at="2030-01-01T00:00:00+00:00", verified_answer=None,
                   next_step="check_reviewer", issues=["Сервер рецензента недоступен."])
        write_json(self.root / "checks/reviews/new.json", bad)
        result = self.cli("--from-last-e", "--no-history", "--json")
        self.assertEqual(result.returncode, 1, result.stderr)
        final = json.loads(result.stdout)
        self.assertEqual(final["state"], "blocked")
        self.assertIsNone(final["answer"])
        self.assertNotIn("450 000", final["text"])


if __name__ == "__main__":
    unittest.main()
