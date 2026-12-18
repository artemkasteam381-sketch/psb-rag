"""Сравнение по номерам договоров. Реальная база, BM25, без запросов к Ollama."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, *(ROOT / ("block " + c) for c in "BCD")):
    sys.path.insert(0, str(folder))

from search.catalog import Catalog
from search.engine import SearchEngine
from search.settings import load_config
from ollama_client import Settings
from question_analyzer import analyze_request, comparison_request
from context_builder import ContextSettings, prepare_context
from answer_generator import system_message, validate_context


QUESTION = ("Сравни сроки оплаты у «Альфа-Трейд» по П-17/2024 и у «Альфа-Трейдинг» по ПТ-05/2023. "
            "От какого события идёт отсчёт в каждом случае?")


def prepare(q, history=()):
    return dict(request_id="current", conversation_id="conv", history=list(history),
                current_message=dict(id="msg", request_id="current", role="user", content=q))


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(Path(load_config()["repository"]))
        engine = SearchEngine(cls.catalog, load_config(profile="bm25")["search"])
        cls.retriever = SimpleNamespace(retrieve=lambda query, top_k:
                                        cls.catalog.context(engine.best(query, top_k), top_k))
        cls.settings = ContextSettings(context_window=16384, prompt_reserve=len(system_message().encode()),
                                       answer_reserve=2048, top_k=8, max_fragments=40)

    def context(self, q, history=()):
        a = prepare(q, history)
        b = analyze_request(a, client=SimpleNamespace(settings=Settings()), contract_search=True)
        self.assertEqual(b["attempts"], [])
        self.assertEqual(b["routing"]["reason"], "contract_comparison")
        self.assertEqual(b["analysis"]["status"], "ready_for_retrieval")
        c = prepare_context(a, b, self.retriever, self.settings)
        self.assertEqual(c["state"], "ready", c["error"])
        payload, _ = validate_context(c)
        self.assertEqual(payload["question"], q)
        self.assertEqual(payload["resolved_question"], q)
        self.assertEqual(c["queries"], b["analysis"]["search_queries"])
        self.assertNotIn(q, c["queries"])
        return c, payload

    def test_both_deadlines_and_distinct_events_reach_d(self):
        c, payload = self.context(QUESTION)
        self.assertEqual(len(c["queries"]), 2)
        for i, (num, supplier, phrase) in enumerate([
            ("П-17/2024", "«Альфа-Трейд»", "30 (тридцати) календарных дней с даты подписания"),
            ("ПТ-05/2023", "«Альфа-Трейдинг»", "45 (сорока пяти) календарных дней с даты поставки"),
        ]):
            self.assertIn(num, c["queries"][i])
            self.assertNotIn(num, c["queries"][1-i])
            self.assertFalse(any(token in c["queries"][i] for token in ("30", "45", "УПД")))
            texts = [s["text"] for s in payload["source_fragments"] if num in s["document"]]
            self.assertTrue(any(phrase in text for text in texts))
            self.assertTrue(any(supplier in text for text in texts))
        self.assertTrue(any("УПД) на соответствующую партию" in x["text"] for x in payload["source_fragments"]))

    def test_previous_dialog_does_not_replace_supplier_or_target(self):
        history = [dict(id="prior1", role="user", content="Штраф по А-99/2099?"),
                   dict(id="prior2", role="assistant", content="Договор А-99/2099 не найден в базе.")]
        c, payload = self.context(QUESTION, history)
        self.assertEqual(payload["history"], history)
        self.assertTrue(all("А-99" not in query for query in c["queries"]))
        self.assertTrue(all(f["source_message_id"] == "msg" for f in payload["user_stated_facts"]))

    def test_new_numbers_other_topic_normalized_dedup(self):
        result, _ = comparison_request(prepare(
            "Сопоставьте сроки поставки по Р‑06/2022, Б-99/2023 и М-1/2024. Начните с Р-06/2022."))
        self.assertEqual([f["value"] for f in result["facts"]], ["Р‑06/2022", "Б-99/2023", "М-1/2024"])
        self.assertEqual(len(result["search_queries"]), 3)
        for query in result["search_queries"]:
            self.assertIn("поставки", query)
            self.assertNotIn("Оплачивать", query)

    def test_real_ambiguities_and_mixed_documents_keep_standard_route(self):
        for q in ("Уточни, я имел в виду П-17/2024 или ПТ-05/2023?",
                  "Сравни П-17/2024 и ПТ-05/2023.",
                  "Сравни, пожалуйста, П-17/2024 и ПТ-05/2023.",
                  "Сравни сроки оплаты П-17/2024 и ПТ-05/2023 по 44-ФЗ.",
                  "Сравни условия по П-17/2024 и П‑17/2024.",
                  "Сравни срок по П-17/2024 и срок по ст. 5 закона.",
                  "Не сравнивай сроки П-17/2024 и ПТ-05/2023, выбери последний.",
                  "Сравни сроки по договорам А-01/2022 или А-02/2023 с А-03/2025.",
                  "А сколько дней на оплату?"):
            with self.subTest(q=q):
                self.assertIsNone(comparison_request(prepare(q)))

    def test_one_missing_number_keeps_other_source_and_marks_gap(self):
        q = "Сравни сроки оплаты по договорам П-17/2024 и А-99/2099."
        c, payload = self.context(q)
        self.assertTrue(all("П-17/2024" in s["document"] for s in payload["source_fragments"]))
        self.assertIn("А-99/2099", payload["open_questions"][0]["item"])
        self.assertEqual(c["retrieval_calls"][1]["hit_ids"], [])

    def test_bad_model_output_still_fails_validation_outside_comparisons(self):
        requests = []
        def chat(messages, schema):
            requests.append(messages[1]["content"])
            return {"message": {"content": '{"status":"needs_clarification",'
                    '"relation_to_history":"unclear","standalone_question":"Какой договор?",'
                    '"subquestions":["Какой договор?"],"facts":[],"search_queries":[],'
                    '"missing_information":[],"clarifying_question":"Уточните договор."}'}}
        b = analyze_request(prepare("К какому сроку нужно заплатить?"),
                            client=SimpleNamespace(settings=Settings(), chat=chat), contract_search=True)
        self.assertEqual(b["state"], "validation_failed")
        self.assertEqual(len(b["attempts"]), 2)
        self.assertIn("верни ready_for_retrieval", requests[1])
        self.assertNotIn("верни ready_for_retrieval", b["error"])
        self.assertIn("blocking=true", b["error"])


if __name__ == "__main__":
    unittest.main()
