"""Настоящий BM25 по присланному корпусу, адаптер C и цепочка через HTTP Ollama."""

from contextlib import closing, contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search.catalog import Catalog
from search.engine import EMBEDDERS, SearchEngine, load_vectors
from search.service import serve
from search.settings import load_config
from search_adapter import retrieve


QUESTION = "Какова арендная плата по договору А-08/2024 и когда её нужно вносить?"
AMOUNT = "Арендная плата составляет 450 000 (четыреста пятьдесят тысяч) рублей в месяц, включая НДС."
DUE = "Арендная плата вносится ежемесячно, не позднее 5-го числа текущего месяца."


@contextmanager
def ollama_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.respond({"models": [{"name": "test-model"}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            properties = payload["format"]["properties"]
            user = json.loads(payload["messages"][1]["content"])
            if "standalone_question" in properties:
                answer = {"status": "ready_for_retrieval", "relation_to_history": "continuation",
                    "standalone_question": QUESTION, "subquestions": [QUESTION], "search_queries": [QUESTION],
                    "facts": [], "missing_information": [], "clarifying_question": None}
            elif "claims" in properties:
                claims = []
                for text, quote in (("Арендная плата составляет 450 000 рублей в месяц, включая НДС.", AMOUNT),
                                    ("Оплату вносят не позднее 5-го числа текущего месяца.", DUE)):
                    chunk = next(c for c in user["source_fragments"] if quote in c["text"])
                    claims.append({"text": text, "citations": [{"chunk_id": chunk["id"], "quote": quote}]})
                answer = {"status": "answered", "claims": claims, "missing_information": [], "clarifying_question": None}
            else:
                draft = user["draft"]
                answer = {
                    "claim_checks": [{"index": index, "verdict": "supported", "reason": "Условие есть в цитате.",
                                      "evidence": [claim["citations"][0]]}
                                     for index, claim in enumerate(draft["claims"], 1)],
                    "coverage": {"verdict": "pass", "reason": "Даны сумма и срок.", "evidence": []},
                    "status": {"verdict": "pass", "reason": "Статус соответствует контексту.", "evidence": []}}
            self.respond({"model": "test-model", "done": True, "done_reason": "stop",
                          "message": {"content": json.dumps(answer, ensure_ascii=False)}})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = Thread(target=lambda: httpd.serve_forever(poll_interval=0.02), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}", calls
        finally:
            httpd.shutdown()
            thread.join(timeout=3)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(Path(load_config()["repository"]))
        cls.config = load_config(profile="bm25")
        cls.engine = SearchEngine(cls.catalog, cls.config["search"])

    def test_every_point_has_exact_origin_and_all_embedding_sets_align(self):
        self.assertEqual((len(self.catalog.documents), len(self.catalog.points), len(self.catalog.chunks)), (21, 348, 317))
        for name, (_, dimension) in EMBEDDERS.items():
            matrix = load_vectors(self.catalog, name)
            self.assertEqual(matrix.shape, (348, dimension))
            np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)

    def test_real_bm25_retrieves_payment_and_its_full_source_context(self):
        result = self.engine.best(QUESTION)
        context = self.catalog.context(result, 8)
        sources = context["hits"] + context["context_chunks"]
        self.assertTrue(any(AMOUNT in c["text"] and DUE in c["text"] for c in sources))
        self.assertTrue(any("Арендодатель" in c["text"] and "Северный Склад" in c["text"] for c in sources))
        registry = {c["id"]: c for c in sources}
        self.assertEqual(len(registry), len(sources))
        for chunk in sources:
            self.assertEqual(chunk, self.catalog.chunks[chunk["id"]])
            self.assertTrue(set(chunk["required_ids"]).issubset(registry))

    def test_context_deduplicates_points_and_rejects_changed_text(self):
        result = self.engine.best(QUESTION)
        context = self.catalog.context(result, 8)
        self.assertLess(len(context["hits"]), len(result["sources"]))
        result["sources"][0]["text"] = "Подменённый текст."
        with self.assertRaises(ValueError):
            self.catalog.context(result, 8)

    def test_empty_lexical_match_and_invalid_topk_remain_distinct(self):
        self.assertEqual(self.engine.best("zzxxqqvv92831")["sources"], [])
        for value in (0, True, 31):
            with self.assertRaises(ValueError):
                self.engine.best(QUESTION, value)

    def test_cached_result_is_independent_of_caller_mutation(self):
        one = self.engine.best(QUESTION)
        one["sources"][0]["text"] = "Изменено вызывающим кодом."
        two = self.engine.best(QUESTION)
        self.assertNotEqual(two["sources"][0]["text"], one["sources"][0]["text"])
        self.assertTrue(two["retrieval"]["cache_hit"])

    def test_hybrid_uses_the_matching_vector_space_and_reranker_order(self):
        config = load_config(profile="compact")["search"]
        matrix = load_vectors(self.catalog, "qwen3_06b")
        target = next(i for i,p in enumerate(self.catalog.points) if AMOUNT in p["text"])
        seen = []

        def ranker(query, points):
            seen.extend(points)
            return [1.0 if AMOUNT in p["text"] else 0.0 for p in points], []

        engine = SearchEngine(self.catalog, config, encoder=lambda query: matrix[target], reranker=ranker)
        result = engine.best(QUESTION)
        self.assertEqual(result["sources"][0]["point_id"], self.catalog.points[target]["point_id"])
        self.assertTrue(result["sources"][0]["scores"]["dense"] is not None)
        self.assertTrue(result["sources"][0]["scores"]["reranker"] == 1)
        self.assertEqual(len(seen), 30)

    def test_http_adapter_delivers_real_context_and_preserves_errors(self):
        with TemporaryDirectory() as temporary:
            with serve(self.engine, temporary) as url:
                with patch.dict(os.environ, RAG_SEARCH_URL=url):
                    context = retrieve(QUESTION, top_k=8)
                    self.assertTrue(context["hits"])
                    self.assertTrue(Path(context["retrieval"]["trace_file"]).is_file())
                    with self.assertRaises(RuntimeError):
                        retrieve("", top_k=8)


class PipelineTests(unittest.TestCase):
    def test_launcher_retrieves_from_database_and_publishes_a_followup_safe_answer(self):
        with TemporaryDirectory(prefix="RAG прототип ") as temporary:
            directory = Path(temporary)
            config = load_config(profile="bm25")
            source = json.loads((ROOT / "rag_config.json").read_text())
            source.update(repository=str(Path(load_config()["repository"])), data_dir=str(directory / "data"))
            config_file = directory / "config.json"
            config_file.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")
            with ollama_server() as (url, calls):
                base = [sys.executable, str(ROOT / "run_rag.py"), "chat", "--profile", "bm25", "--config", str(config_file),
                        "--model", "test-model", "--base-url", url, "--json"]
                one = subprocess.run([*base, "--question", QUESTION], capture_output=True, encoding="utf-8", timeout=60)
                self.assertEqual(one.returncode, 0, one.stderr + one.stdout)
                first = json.loads(one.stdout)
                self.assertEqual(first["state"], "ready", first)
                self.assertEqual(first["publication"]["state"], "saved")
                self.assertIn("450 000", first["text"])
                self.assertTrue(any("#chunk-" in c["id"] for c in first["sources"]))
                # Номер есть в первом вопросе. Вызываются только D и E.
                self.assertEqual(len(calls), 2)
                self.assertIn("claims", calls[0]["format"]["properties"])
                self.assertIn("claim_checks", calls[1]["format"]["properties"])
                two = subprocess.run([*base, "--question", "А до какого числа платить?", "--conversation", first["conversation_id"]],
                                     capture_output=True, encoding="utf-8", timeout=60)
                self.assertEqual(two.returncode, 0, two.stderr + two.stdout)
                self.assertEqual(len(calls), 5)
                history = json.loads(calls[2]["messages"][1]["content"])["messages"]
                self.assertEqual([m["role"] for m in history], ["user", "assistant", "user"])
                self.assertEqual(history[1]["content"], first["text"])
                self.assertTrue(list((directory / "data/search").glob("*.json")))
            with closing(sqlite3.connect(directory / "data/chat.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM block_f_publications").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
