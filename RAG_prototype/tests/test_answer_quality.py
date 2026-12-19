"""Реальные документы и BM25. Детерминированные ответы HTTP-клиентов D/E, без Ollama."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] + [str(ROOT / f"block {b}") for b in "BCDEF"]

from search.catalog import Catalog
from search.engine import SearchEngine
from search.settings import load_config
from question_analyzer import analyze_request
from ollama_client import Settings
from context_builder import prepare_context, ContextSettings
from clause_support import METHOD, make_plan
from answer_generator import compact, generate_answer, system_message
from answer_schema import validate_draft
from verification import verify
from final_answer import make_final

QUESTIONS = {
    1: 'Сколько в месяц нужно платить за аренду по А-08/2024, входит ли НДС и до какого числа нужно внести плату?',
    2: 'Сравни сроки оплаты у «Альфа-Трейд» по П-17/2024 и у «Альфа-Трейдинг» по ПТ-05/2023. От какого события идёт отсчёт в каждом случае?',
    3: 'Куда везти партию по договору П-17/2024, если спецификацию подписали 1 октября 2024 года? Назови адрес и объясни выбор.',
    4: 'Куда везти партию по договору П-17/2024, если спецификацию подписали 2 октября 2024 года? Назови адрес и объясни выбор.',
    5: 'В мае 2025 года «Меридиан» согласует обычный нетиповой договор ровно на 3 000 000 рублей. Особых условий нет. Нужен ли финансовый директор только из-за суммы?',
    6: 'В мае 2025 года «Меридиан» выступает поручителем по нетиповому договору на 100 000 рублей. Нужно ли согласование с финансовым директором?',
    7: '12 мая 2025 года «Меридиан» планирует подписать договор с иностранным контрагентом. Какие специальные проверки нужны до подписания? Можно ли подписать без заключения комплаенса?',
    8: 'По А-08/2024 как часто и на сколько процентов можно повысить арендную плату? За сколько дней об этом должны предупредить?',
    9: 'Какой штраф за досрочное расторжение установлен в договоре аренды № А-99/2099?',
    10: 'Сколько у нас дней на оплату по договору поставки?',
}

class Model:
    """Ответы специально заданы тестом. Оценку качества Qwen этот класс не выполняет."""
    def __init__(self, *replies):
        self.settings = Settings(model="fixture", num_ctx=32768, num_predict=2048)
        self.replies = iter(replies)
        self.calls = []

    def chat(self, messages, schema):
        self.calls.append((messages, schema))
        item = next(self.replies)
        if isinstance(item, Exception):
            raise item
        return {"message": {"content": compact(item)}}


def review(draft):
    rows = [dict(index=i, verdict="supported", reason="Тест ссылок.",
                 evidence=[f"C{i}.{j}" for j in range(1, len(c["citations"]) + 1)])
            for i, c in enumerate(draft["claims"], 1)]
    return dict(claim_checks=rows, coverage=dict(verdict="pass", reason="Тест.", evidence=[]),
                status=dict(verdict="pass", reason="Тест.", evidence=[]))


def text(answer):
    return "\n".join(c["text"] for c in answer["claims"])


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cat = Catalog(Path(load_config()["repository"]))
        engine = SearchEngine(cat, load_config(profile="bm25")["search"])
        cls.backend = SimpleNamespace(retrieve=lambda q, top_k: cat.context(engine.best(q, top_k), top_k))
        cls.settings = ContextSettings(context_window=16384, prompt_reserve=len(system_message().encode()),
                                       answer_reserve=2048, top_k=8, max_fragments=40)

    def context(self, i, query=None):
        q = query or QUESTIONS[i]
        a = dict(request_id="r", conversation_id="c", history=[],
                 current_message=dict(role="user", id="m", request_id="r", content=q))
        b = analyze_request(a, client=Model(), contract_search=True)
        self.assertEqual(b["state"], "ok")
        self.assertEqual(b["attempts"], [])
        c = prepare_context(a, b, self.backend, self.settings)
        self.assertEqual(c["state"], "needs_clarification" if i == 10 else "ready")
        return c

    def candidate(self, i, query=None):
        c = self.context(i, query)
        plan = make_plan(c["generator_input"])
        self.assertIsNotNone(plan)
        result = plan.extract()
        self.assertIsNone(plan.issue(result))
        validate_draft(compact(result), c["source_fragments"])
        return c, result

    def recover(self, c, bad):
        gen = Model(bad)
        d = generate_answer(c, gen)
        self.assertEqual((d["state"], d["generation_method"]), ("draft_ready", METHOD))
        self.assertEqual((len(gen.calls), len(d["attempts"])), (1, 2))
        self.assertEqual(json.loads(d["attempts"][0]["raw_response"]), bad)
        self.assertTrue(d["attempts"][0]["validation_error"])
        reviewer = Model(review(d["draft"]))
        e = verify(d, judge=reviewer, original_c=c)
        self.assertEqual(e["state"], "passed", e["issues"])
        self.assertEqual(len(reviewer.calls), 1)
        result = make_final(e, draft=d, original_c=c)
        self.assertEqual(result["state"], "ready", result["issues"])
        self.assertEqual(result["checks"]["semantic_method"], "qwen")
        self.assertEqual(result["checks"]["generation_method"], METHOD)
        return result["answer"]

    def test_payment_date_omitted_even_when_same_chunk_was_cited(self):
        c, first = self.candidate(1)
        first["claims"].pop()
        result = text(self.recover(c, first))
        for s in ("450 000", "НДС", "не позднее 5-го числа текущего месяца"):
            self.assertIn(s, result)

    def test_complete_draft_is_not_replaced(self):
        c, first = self.candidate(1)
        first["claims"][0]["text"] = "В месяц нужно платить 450 000 рублей с НДС."
        d = generate_answer(c, Model(first))
        self.assertEqual((d["draft"], d["generation_method"], len(d["attempts"])), (first, "qwen", 1))

    def test_short_evidence_points_to_each_own_contract(self):
        c, good = self.candidate(2)
        self.assertIn("30 календарных дней", good["claims"][0]["text"])
        self.assertIn("подписания", good["claims"][0]["text"])
        self.assertIn("45 календарных дней с даты поставки", good["claims"][1]["text"])
        d = generate_answer(c, Model(good))
        judge = Model(review(good))
        e = verify(d, judge=judge)
        self.assertEqual(e["state"], "passed", e["issues"])
        props = judge.calls[0][1]["properties"]["claim_checks"]["items"]["properties"]
        self.assertIn("C2.1", props["evidence"]["items"]["enum"])
        sem = e["checks"][-1]["semantic"]
        self.assertEqual(sem["review"]["claim_checks"][1]["evidence"], good["claims"][1]["citations"])
        sem["raw_response"] = sem["raw_response"].replace("C2.1", "C1.1")
        self.assertEqual(make_final(e, draft=d)["state"], "input_error")

    def test_unbound_evidence_or_other_claim_cannot_pass(self):
        c, good = self.candidate(2)
        d = generate_answer(c, Model(good))
        for label in ("C2.1", "S1", "C1.10", "X", {"chunk_id": "wrong", "quote": "fake"}):
            with self.subTest(label=label):
                bad = review(good)
                bad["claim_checks"][0]["evidence"] = [label]
                e = verify(d, judge=Model(bad))
                self.assertEqual(e["state"], "checker_error")
                self.assertIsNone(e["verified_answer"])

    def test_after_is_strict_and_address_requires_source_and_amendment(self):
        for i, target in [(3, "Складская"), (4, "Заводская")]:
            c, wrong = self.candidate(i)
            wrong["clarifying_question"] = "Уточните дату."
            fixed = self.recover(c, wrong)
            self.assertIn(target, text(fixed))
            self.assertIn("после", text(fixed))
            self.assertTrue(any("подписаны после" in r["quote"] for r in fixed["claims"][0]["citations"]))
        self.assertIn("Складская", text(self.candidate(3, QUESTIONS[3].replace("1 октября", "30 сентября"))[1]))

    def test_threshold_changes_at_one_ruble_without_modifying_user_facts(self):
        for amount, expected in [("2 999 999", "Нет."), ("3 000 000", "Нет."), ("3 000 001", "Да.")]:
            q = QUESTIONS[5].replace("3 000 000", amount)
            c, result = self.candidate(5, q)
            facts = c["generator_input"]["user_stated_facts"]
            self.assertEqual([f["value"] for f in facts], ["мае 2025", amount + " рублей"])
            for f in facts:
                self.assertIn(f["value"], f["quote"])
                self.assertIn(f["quote"], q)
            self.assertTrue(text(result).startswith(expected))
            self.assertIn("01.03.2025", text(result))
            self.assertIn("свыше 3 000 000", text(result))

    def test_exception_overrides_amount(self):
        for role in ("поручителем", "залогодателем"):
            q = QUESTIONS[6].replace("поручителем", role)
            c, answer = self.candidate(6, q)
            self.assertIn(role, text(answer))
            self.assertIn("независимо от суммы", text(answer))
            self.assertTrue(text(answer).startswith("Да."))

    def test_sanctions_alone_do_not_cover_all_controls(self):
        c, first = self.candidate(7)
        first.update(status="partial", claims=[first["claims"][1]], missing_information=["Номер и сумма договора"])
        result = self.recover(c, first)
        self.assertEqual(result["status"], "answered")
        for word in ("прав", "спор", "валютный контроль", "санкционную", "СЭД", "не допускаются"):
            self.assertIn(word, text(result))

    def test_missing_notice_is_partial(self):
        c, first = self.candidate(8)
        first.update(status="answered", missing_information=[])
        first["claims"][0]["text"] = "Повысить можно на 7% один раз в год."
        result = self.recover(c, first)
        self.assertEqual(result["status"], "partial")
        self.assertIn("письменно", text(result))
        self.assertIn("в днях", result["missing_information"][0])
        self.assertNotRegex(text(result), r"\d+\s+дней")

    def test_existing_document_refusal_and_minimal_clarification(self):
        for i in (9, 10):
            c = self.context(i)
            d = generate_answer(c, Model())
            f = make_final(verify(d, judge=Model(), original_c=c), draft=d, original_c=c)
            if i == 9:
                self.assertEqual(f["answer"]["status"], "insufficient_context")
                self.assertIn("не найден", f["text"])
            else:
                self.assertEqual(f["state"], "clarification")
                self.assertIn("или название поставщика", f["text"])
                self.assertNotIn("дату", f["text"])

    def test_changed_source_moves_boundary_without_a_code_change(self):
        for i, old, new, expected in [
            (4, "после 1 октября", "после 7 октября", "Складская"),
            (5, "3 000 000 (трёх миллионов)", "2 000 000 (двух миллионов)", "Да."),
            (1, "5-го числа", "12-го числа", "12-го числа"),
            (2, "45 (сорока пяти)", "25 (двадцати пяти)", "25 календарных дней"),
        ]:
            p = deepcopy(self.context(i)["generator_input"])
            for chunk in p["source_fragments"]:
                chunk["text"] = chunk["text"].replace(old, new)
            self.assertIn(expected, text(make_plan(p).extract()))

    def test_conflicting_sources_missing_supplement_or_invalid_date_disable_extraction(self):
        for i, remove in [(3, "amendment"), (5, "regulation"), (7, "internal_document")]:
            p = self.context(i)["generator_input"]
            p["source_fragments"] = [s for s in p["source_fragments"] if s["metadata"]["source_type"] != remove]
            self.assertIsNone(make_plan(p))
        p = self.context(4)["generator_input"]
        p["question"] = p["resolved_question"] = p["question"].replace("2 октября", "31 февраля")
        self.assertIsNone(make_plan(p))
        p = self.context(1)["generator_input"]
        p["source_fragments"].append(deepcopy(p["source_fragments"][0]))
        self.assertIsNone(make_plan(p))
        p = self.context(8)["generator_input"]
        p["source_fragments"][0]["text"] += "\nАрендодатель обязан предупредить за 20 дней."
        self.assertIsNone(make_plan(p))

    def test_negative_semantic_verdict_and_tampering_still_block(self):
        c, good = self.candidate(3)
        d = generate_answer(c, Model(dict(good, clarifying_question="Дата?")))
        deny = review(d["draft"])
        deny["coverage"]["verdict"] = "fail"
        e = verify(d, judge=Model(deny))
        self.assertEqual(e["state"], "validation_failed")
        self.assertIsNone(e["verified_answer"])
        bad = deepcopy(d)
        bad["draft"]["claims"][0]["text"] = "Неверный адрес."
        bad["attempts"][1]["raw_response"] = compact(bad["draft"])
        self.assertEqual(verify(bad, judge=Model(review(bad["draft"])))["state"], "input_error")
        self.assertEqual(verify(d, mode="manual")["state"], "review_required")

    def test_technical_error_is_not_an_answer(self):
        c = self.context(3)
        d = generate_answer(c, Model(RuntimeError("Нет связи")))
        self.assertEqual(d["state"], "generation_error")
        self.assertIsNone(d["draft"])

    def test_historical_or_mismatched_rules_do_not_become_current(self):
        for i, old, new in [(5, "мае 2025", "феврале 2025"), (7, "12 мая", "20 апреля")]:
            c = self.context(i, QUESTIONS[i].replace(old, new))
            self.assertIsNone(make_plan(c["generator_input"]))
        p = self.context(7)["generator_input"]
        for s in p["source_fragments"]:
            if s["metadata"]["source_type"] == "internal_document":
                s["text"] = s["text"].replace("п. 5.4", "п. 5.3")
        self.assertIsNone(make_plan(p))

    def test_wrong_contract_and_retracted_inputs_keep_normal_route(self):
        p = self.context(4)["generator_input"]
        for s in p["source_fragments"]:
            if s["metadata"]["source_type"] == "amendment":
                s["text"] = s["text"].replace("П-17/2024", "Д-81/2024")
        self.assertIsNone(make_plan(p))
        for change in ("", "метка", "ранее"):
            p = self.context(5)["generator_input"]
            p["user_stated_facts"][0]["value"] = change
            self.assertIsNone(make_plan(p))

    def test_explicit_contradiction_still_requires_rejection(self):
        c, good = self.candidate(2)
        d = generate_answer(c, Model(good))
        bad = review(good)
        bad["claim_checks"][0].update(verdict="contradicted", evidence=["S1"])
        e = verify(d, judge=Model(bad))
        self.assertEqual(e["state"], "validation_failed")
        proof = e["checks"][0]["semantic"]["review"]["claim_checks"][0]["evidence"][0]
        self.assertEqual(proof["quote"], c["source_fragments"][0]["text"])

    def test_unrelated_questions_retain_two_model_attempts_and_can_ask(self):
        c = self.context(1, "Какие платежи отдельно оплачивают по аренде А-08/2024?")
        first = dict(status="insufficient_context", claims=[], missing_information=["Что за счёт?"],
                     clarifying_question="Уточните счёт.")
        second = dict(first, status="needs_clarification")
        client = Model(first, second)
        d = generate_answer(c, client)
        self.assertEqual((len(client.calls), d["draft"]), (2, second))
        self.assertIn("JSON null", client.calls[1][0][1]["content"])


if __name__ == "__main__":
    unittest.main()
