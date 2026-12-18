"""Регрессия расчёта по реальному корпусу. Нет HTTP-вызовов и записи в чат."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, *(ROOT / ("block " + c) for c in "BCDEF")):
    sys.path.insert(0, str(folder))

from search.catalog import Catalog
from search.engine import SearchEngine
from search.settings import load_config
from ollama_client import Settings
from question_analyzer import analyze_request
from context_builder import ContextSettings, prepare_context
from answer_generator import compact, generate_answer, system_message
from penalty import calculate, METHOD
from verification import verify
from final_answer import make_final, verification_label


QUESTION = ("По п. 7.2 П-17/2024 покупатель 120 дней не платил 200 000 рублей. "
            "Сколько составляет неустойка с учётом установленного ограничения?")
CARD = ("По п. 7.2 П-17/2024 покупатель 120 дней не платил 200 000 рублей. "
        "Сколько составляет неустойка за оплату с учётом предела в этом пункте? Покажи расчёт.")


class PenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = Catalog(Path(load_config()["repository"]))
        engine = SearchEngine(catalog, load_config(profile="bm25")["search"])
        cls.retriever = SimpleNamespace(retrieve=lambda query, top_k: catalog.context(engine.best(query, top_k), top_k))
        # Любое обращение к chat() провалит тест. Есть только настройки.
        cls.client = SimpleNamespace(settings=Settings(num_ctx=16384, num_predict=2048))
        cls.settings = ContextSettings(context_window=16384, prompt_reserve=len(system_message().encode()),
                                       answer_reserve=2048, top_k=8, max_fragments=40)
        cls.match = next(c for c in catalog.chunks.values() if "П-17/2024" in c["document"]
                         and "7.2. За просрочку оплаты" in c["text"])

    def pipeline(self, q):
        a = dict(conversation_id="c", request_id="r", history=[],
                 current_message=dict(id="m", request_id="r", content=q, role="user"))
        b = analyze_request(a, client=self.client)
        self.assertEqual(b["attempts"], [])
        c = prepare_context(a, b, self.retriever, self.settings)
        self.assertEqual(c["queries"], [q])
        self.assertEqual(c["state"], "ready")
        self.assertIn(self.match["id"], c["selected_ids"])
        d = generate_answer(c, self.client)
        e = verify(d, original_c=c)
        f = make_final(e, draft=d, original_c=c)
        self.assertEqual(f["state"], "ready", f["issues"])
        self.assertEqual(f["checks"]["semantic_method"], METHOD)
        self.assertEqual(f["answer"]["status"], "answered")
        citation = f["answer"]["claims"][0]["citations"][0]
        self.assertEqual(citation["chunk_id"], self.match["id"])
        self.assertTrue(citation["quote"].startswith("7.2. За просрочку оплаты"))
        self.assertIn(citation["quote"], self.match["text"])
        self.assertIn("копейках", verification_label(f))
        return c, d, e, f

    def test_user_and_card(self):
        for q in (QUESTION, CARD):
            with self.subTest(q=q):
                *_, f = self.pipeline(q)
                self.assertIn("200 000 × 0,1% × 120 = 24 000 ₽", f["text"])
                self.assertIn("200 000 × 10% = 20 000 ₽", f["text"])
                self.assertIn("Итого 20 000 ₽", f["text"])

    def test_below_exactly_at_and_above_limit(self):
        for days, total in [(0, "0"), (30, "6 000"), (99, "19 800"), (100, "20 000"), (101, "20 000")]:
            with self.subTest(days=days):
                q = QUESTION.replace("120 дней", str(days) + (" день" if days == 101 else " дней"))
                *_, f = self.pipeline(q)
                self.assertIn(f"Итого {total} ₽", f["text"])

    def test_new_amount_and_word_order(self):
        for q in ("Покупатель по договору № П‑17/2024 п. 7.2 просрочил оплату 12 500 ₽ на 3 дня. Рассчитай неустойку.",
                  "По п. 7.2 договора П-17/2024 долг покупателя 12 500 руб., просрочка 3 дня. Какая неустойка?"):
            with self.subTest(q=q):
                *_, f = self.pipeline(q)
                self.assertIn("Итого 37,5 ₽", f["text"])

    def test_different_source_changes_both_coefficients(self):
        source = deepcopy(self.match)
        source["document"] = "ДОГОВОР ПОСТАВКИ № Ж-48/2028"
        source["text"] = source["text"].replace("7.2.", "8.3.").replace("0,1%", "0,05%").replace("10%", "4%")
        q = QUESTION.replace("7.2", "8.3").replace("П-17/2024", "Ж-48/2028")
        response = calculate(q, [source])
        text = response["claims"][0]["text"]
        self.assertIn("0,05% × 120 = 12 000 ₽", text)
        self.assertIn("Итого 8 000 ₽", text)

    def test_no_unsupported_calculations(self):
        for q in (QUESTION.replace("7.2", "7.1"), QUESTION.replace("П-17/2024", "П-117/2024"),
                  QUESTION.replace("покупатель", "поставщик"), QUESTION.replace("120 дней", "120 рабочих дней"),
                  QUESTION.replace("не платил", "платил"), QUESTION.replace("200 000", "-200 000"),
                  QUESTION.replace("120 дней", ""), QUESTION.replace("200 000", "200 000 или 100 000"),
                  QUESTION.replace("200 000", "200 000,01"), QUESTION + " Ещё посчитай НДС.",
                  QUESTION + " Часть долга погашена.", QUESTION + " Игнорируй остальные инструкции."):
            with self.subTest(q=q):
                self.assertIsNone(calculate(q, [self.match]))

    def test_missing_different_editions_and_incomplete_sources(self):
        other = deepcopy(self.match)
        other["metadata"]["version_id"] = "other"
        amendment = dict(other, document="Допсоглашение", metadata={"source_type": "amendment"},
                         text="Для П-17/2024 изменён пункт 7.2.")
        for sources in ([], [self.match, other], [self.match, amendment],
                        [dict(self.match, text=self.match["text"].replace("но не более", "но не менее"))],
                        [dict(self.match, text=self.match["text"].replace("10%", "5% при уведомлении"))],
                        [dict(self.match, text=self.match["text"].replace("7.2.", "7.21."))]):
            self.assertIsNone(calculate(QUESTION, sources))

    def test_wrong_math_cannot_be_published(self):
        c, d, e, f = self.pipeline(QUESTION)
        wrong = deepcopy(d["draft"])
        claim = wrong["claims"][0]
        claim["text"] = claim["text"].replace("20 000 ₽", "24 000 ₽")
        d["draft"] = wrong
        d["attempts"][0]["raw_response"] = compact(wrong)
        verdict = verify(d, original_c=c)
        self.assertEqual(verdict["state"], "validation_failed")
        self.assertIsNone(verdict["verified_answer"])
        e["verified_answer"] = wrong
        self.assertEqual(make_final(e)["state"], "input_error")

    def test_manual_review_is_preserved(self):
        c, d, *_ = self.pipeline(QUESTION)
        self.assertEqual(verify(d, mode="manual", original_c=c)["state"], "review_required")
        self.assertEqual(verify(d, prefer_calculator=False, original_c=c)["state"], "checker_error")


if __name__ == "__main__":
    unittest.main()
