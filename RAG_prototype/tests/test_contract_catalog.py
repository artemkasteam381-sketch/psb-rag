"""Сверка по всем документам и проверки истории. Запуск не требует Ollama."""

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
from question_analyzer import analyze_request, contract_request
from context_builder import ContextSettings, prepare_context
from contract_lookup import METHOD, build_index, missing_number
from answer_generator import generate_answer, compact
from verification import verify
from final_answer import make_final, render


Q = "Какой штраф за досрочное расторжение установлен в договоре аренды № А-99/2099?"
OLD = ("Подтвердите, пожалуйста, наличие договора аренды с номером А-99/2099 "
       "в доступных документах или уточните его точный номер.")
LOOP = ("Пользователь подтвердил наличие договора, но не указал точный номер. "
        "Пожалуйста, уточните точный номер договора аренды А-99/2099.")


def prepared(*texts):
    messages = [dict(id=f"m{i}", request_id=f"r{i//2}", role="assistant" if i % 2 else "user", content=t)
                for i, t in enumerate(texts)]
    return dict(conversation_id="c", request_id=messages[-1]["request_id"],
                history=messages[:-1], current_message=messages[-1])


class ContractCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog(Path(load_config()["repository"]))
        cls.engine = SearchEngine(cls.catalog, load_config(profile="bm25")["search"])
        cls.backend = SimpleNamespace(retrieve=lambda query, top_k:
                                      cls.catalog.context(cls.engine.best(query, top_k), top_k))
        cls.client = SimpleNamespace(settings=Settings(num_ctx=16384))

    def context(self, *texts, backend=None):
        a = prepared(*texts)
        b = analyze_request(a, client=self.client, contract_search=True)
        self.assertEqual(b["analysis"]["status"], "ready_for_retrieval")
        self.assertEqual(b["attempts"], [])
        c = prepare_context(a, b, backend or self.backend, ContextSettings(context_window=16384, top_k=8))
        return b, c

    def chain(self, *texts):
        b, c = self.context(*texts)
        self.assertEqual(c["state"], "ready", c["error"])
        self.assertEqual(c["source_fragments"], [])
        self.assertEqual(len(c["retrieval_calls"]), 1)
        self.assertEqual(c["retrieval_calls"][0]["mode"], METHOD)
        d = generate_answer(c, self.client)
        e = verify(d, original_c=c)
        f = make_final(e, draft=d, original_c=c)
        self.assertEqual(f["state"], "ready", f["issues"])
        self.assertEqual(f["answer"]["status"], "insufficient_context")
        self.assertEqual(f["answer"]["claims"], [])
        self.assertEqual(f["sources"], [])
        self.assertIsNone(f["answer"]["clarifying_question"])
        self.assertEqual(f["checks"]["semantic_method"], METHOD)
        self.assertEqual(f["contract_lookup"]["documents_checked"], len(self.catalog.documents))
        self.assertNotIn("А-08/2024", f["text"])
        self.assertNotIn("Переданные источники", render(f, markdown=True))
        return b, c, d, e, f

    def test_s09_full_chain(self):
        b, c, d, e, f = self.chain(Q)
        self.assertEqual(b["routing"]["reason"], "explicit_contract")
        self.assertEqual(c["queries"], [Q])
        self.assertIn("В доступной базе договор № А-99/2099 не найден", f["text"])
        self.assertIn("Размер штрафа за досрочное расторжение", f["text"])
        self.assertNotIn("не существует", f["text"])
        self.assertEqual(make_final(e)["text"], f["text"])

    def test_confirmation_after_v2_and_v3(self):
        reply = self.chain(Q)[-1]["text"]
        for sequence in [(Q, OLD, "подтверждаю"), (Q, OLD, "подтверждаю", LOOP, "Да!"),
                         (Q, reply, "Номер верный."), (Q, reply, "Да, подтверждаю")]:
            with self.subTest(sequence=sequence):
                b, c, d, e, f = self.chain(*sequence)
                self.assertEqual(c["queries"], [Q])
                self.assertEqual(f["question"], sequence[-1])
                self.assertEqual(b["analysis"]["facts"][0]["source_message_id"], "m0")
                self.assertNotIn("Проверьте номер", f["text"])
                self.assertNotIn("не указал", f["text"])

    def test_corrected_number_uses_the_original_subject(self):
        b, c = self.context(Q, OLD, "подтверждаю", LOOP, "Нет, правильный номер А-08/2024.")
        self.assertEqual(b["routing"]["reason"], "corrected_contract")
        self.assertEqual(b["analysis"]["facts"][0]["source_message_id"], "m4")
        self.assertEqual(c["queries"], [Q.replace("А-99/2099", "А-08/2024")])
        self.assertEqual(c["state"], "ready")
        self.assertTrue(c["source_fragments"])
        self.assertTrue(all("А-08/2024" in s["document"] for s in c["source_fragments"]))
        self.assertNotIn("contract_lookup", c["generator_input"])

    def test_confirmation_of_new_number(self):
        after = self.chain(Q, OLD, "Б-41/2025")[-1]["text"]
        b, c, *_, f = self.chain(Q, OLD, "Б-41/2025", after, "подтверждаю")
        self.assertIn("Б-41/2025", f["text"])
        self.assertNotIn("А-99", f["text"])
        self.assertEqual(b["analysis"]["facts"][0]["source_message_id"], "m2")
        self.assertIn("досрочное расторжение", c["queries"][0])

    def test_no_assistant_facts_or_transfer_across_unrelated_turns(self):
        for sequence in [("подтверждаю",), ("Какой штраф?", OLD, "Да"),
                         (Q, "Уточните номер П-17/2024.", "да"),
                         (Q, "Уточните срок просрочки.", "да"),
                         (Q, OLD, "Какая ставка НДС?", "Что уточнить?", "да"),
                         (Q + " И по П-17/2024?",), ("Сколько дней на оплату по договору поставки?",),
                         ("А-99/2099 или П-17/2024?", OLD, "подтверждаю"),
                         ("Сравни по статье 2 закона и договору А-99/2099.",)]:
            with self.subTest(sequence=sequence):
                self.assertIsNone(contract_request(prepared(*sequence)))

    def test_other_numbers_spaces_and_years(self):
        for source, expected in [("пт‑05/2024", "ПТ-05/2024"), ("А - 8 / 2024", "А-8/2024"),
                                 ("РТ–156/2027", "РТ-156/2027"), ("А-008/2024", "А-008/2024")]:
            q = "Какие условия оплаты по договору " + source + "?"
            *_, f = self.chain(q)
            self.assertIn(expected, f["text"])
            self.assertNotIn("штраф", f["text"])

    def test_existing_document_is_not_absent_if_missed_by_ranking(self):
        for n in ("А-08/2024", "а ‑ 08 / 2024", "A-08/2024", "ПТ-05/2023", "П-17/2024"):
            self.assertIsNone(self.catalog.missing_contract(Q.replace("А-99/2099", n)))
        empty = SimpleNamespace(retrieve=lambda *args, **kwargs: {"hits": []})
        _, c = self.context(Q.replace("А-99/2099", "А-08/2024"), backend=empty)
        self.assertEqual(c["state"], "retrieval_empty")
        self.assertEqual(generate_answer(c, self.client)["state"], "no_context")

    def test_related_and_cross_reference_documents(self):
        scope = self.catalog.scoped_documents("Куда доставлять товар по договору П-17/2024?")
        types = {doc["metadata"]["source_type"] for doc in self.catalog.documents
                 if doc["metadata"]["document_id"] in scope}
        self.assertTrue({"contract", "amendment"}.issubset(types))
        self.assertIsNone(self.catalog.scoped_documents("Сравни ПТ-05/2023 и П-17/2024."))
        changed = deepcopy(self.catalog.documents)
        changed[-1]["nodes"][0]["own_text"] += "\nСм. А-99/2099"
        self.assertIsNone(missing_number(Q, build_index(changed, "f"*64)))
        changed[0]["parse_status"] = "failed"
        self.assertIsNone(build_index(changed, "f"*64))

    def test_technical_error_is_not_a_negative_lookup(self):
        def fail(*args, **kwargs):
            raise RuntimeError("Сервис временно недоступен")
        _, c = self.context(Q, backend=SimpleNamespace(retrieve=fail))
        self.assertEqual(c["state"], "retrieval_error")
        e = verify(generate_answer(c, self.client))
        self.assertEqual(e["state"], "upstream_not_ready")
        self.assertIsNone(e["verified_answer"])

    def test_tampered_absence_and_invented_fine_are_blocked(self):
        b, c, d, e, f = self.chain(Q)
        bad = deepcopy(c)
        bad["generator_input"]["contract_lookup"]["index"]["rows"].pop()
        bad["generator_input_json"] = compact(bad["generator_input"])
        self.assertEqual(generate_answer(bad, self.client)["state"], "input_error")
        d["draft"]["missing_information"] = ["Штраф составляет 0 рублей."]
        d["attempts"][0]["raw_response"] = compact(d["draft"])
        self.assertEqual(verify(d, original_c=c)["state"], "validation_failed")
        e["verified_answer"]["missing_information"] = ["Штраф составляет 0 рублей."]
        self.assertEqual(make_final(e)["state"], "input_error")

    def test_explicit_review_settings(self):
        _, c, d, *_ = self.chain(Q)
        self.assertEqual(verify(d, mode="manual", original_c=c)["state"], "review_required")
        self.assertEqual(verify(d, prefer_catalog=False, original_c=c)["state"], "checker_error")


if __name__ == "__main__":
    unittest.main()
