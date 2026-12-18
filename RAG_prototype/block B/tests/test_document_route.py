"""Тесты на границу между условиями документов и фактами конкретной сделки."""

import json
import unittest

from test_block_b import fake_ollama, envelope, valid_result, make_prepared
from question_analyzer import analyze_request, direct_calculation, route_document_request
from ollama_client import Settings


QUESTION = ("По п. 7.2 П-17/2024 покупатель 120 дней не платил 200 000 рублей. "
            "Сколько составляет неустойка с учётом установленного ограничения?")
ASK = ("Пожалуйста, уточните: есть ли в вашем распоряжении полный текст договора "
       "П-17/2024 или хотя бы формула расчета неустойки из пункта 7.2?")
ASK_LIMIT = ("Пожалуйста, уточните: в договоре П-17/2024 есть ли специальное условие о том, "
             "что ограничение на неустойку применяется только при превышении определенного "
             "порога, или оно действует автоматически?")


def blocked(clarify=ASK):
    return valid_result(status="needs_clarification", standalone_question=QUESTION,
                        subquestions=[QUESTION], search_queries=[], clarifying_question=clarify,
                        missing_information=[{"item": "Текст договора", "reason": "Нужна формула.", "blocking": True}])


class RoutingTests(unittest.TestCase):
    def test_user_gives_all_inputs_before_any_model_can_interrupt(self):
        for hypothetical in (ASK, ASK_LIMIT, "А действуют ли особые правила?"):
            with self.subTest(hypothetical=hypothetical):
                prepared = make_prepared([("user", QUESTION), ("assistant", hypothetical), ("user", QUESTION)])
                with fake_ollama([envelope(json.dumps(blocked(hypothetical)))]) as (url, calls):
                    report = analyze_request(prepared, Settings(base_url=url))
                self.assertEqual(calls, [])
                self.assertEqual(report["routing"]["reason"], "explicit_calculation_inputs")
                analysis = report["analysis"]
                self.assertEqual(analysis["status"], "ready_for_retrieval")
                self.assertEqual(analysis["search_queries"], [QUESTION])
                self.assertIsNone(analysis["clarifying_question"])
                self.assertEqual(analysis["missing_information"], [])
                self.assertEqual({f["field"]: f["value"] for f in analysis["facts"]},
                                 dict(contract_number="П-17/2024", clause="7.2",
                                      amount="200 000 рублей", delay="120 дней"))
                self.assertTrue(all(f["source_message_id"] == "m3" and f["status"] == "user_stated"
                                    for f in analysis["facts"]))

    def test_missing_or_multiple_operands_keep_normal_analysis(self):
        for q in [QUESTION.replace("120 дней", ""), QUESTION.replace("200 000 рублей", ""),
                  QUESTION + " А если 30 дней?", QUESTION + " И ещё 3 000 ₽.",
                  QUESTION + " А для ПТ-05/2023?", QUESTION.replace("п. 7.2", "п. 7.1 и п. 7.2")]:
            with self.subTest(q=q):
                self.assertIsNone(direct_calculation(make_prepared([("user", q)])))

    def test_different_contract_amount_dashes_and_spaces(self):
        question = "Какая неустойка по пункту 5.3 договора Р‑90/2027 при долге 15 000 ₽ за 4 дня?"
        analysis = direct_calculation(make_prepared([("user", question)]))
        self.assertEqual(analysis["search_queries"], [question])

    def test_contract_text_request_triggers_retrieval_without_extra_model_call(self):
        # Без номера пункта B запускается как обычно. Сохраняем исправление v1.
        q = QUESTION.replace("п. 7.2 ", "")
        prepared = make_prepared([("user", q)])
        result = blocked()
        result["facts"] = [dict(field="amount", value="200 000", quote="200 000 рублей",
                                source_kind="user_text", source_message_id="m1")]
        with fake_ollama([envelope(json.dumps(result))]) as (url, calls):
            report = analyze_request(prepared, Settings(base_url=url))
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["routing"]["original_clarification"], ASK)
        self.assertEqual(json.loads(report["attempts"][0]["raw_response"]), result)
        analysis = report["analysis"]
        self.assertEqual(analysis["status"], "ready_for_retrieval")
        self.assertIsNone(analysis["clarifying_question"])
        self.assertFalse(analysis["missing_information"])
        self.assertEqual(analysis["facts"][0]["value"], "200 000")
        self.assertEqual(analysis["search_queries"], [q])

    def test_different_contract_and_percentage(self):
        q = "Какие пени указаны в А‑08/2024?"
        self.assertEqual(route_document_request(blocked("Какова ставка пеней?"), q)["search_queries"], [q])

    def test_do_not_override_user_specific_gaps_or_ambiguous_references(self):
        for q, ask in [
            ("По п. 7.2 П-17/2024 какая пеня?", "Какова сумма задолженности и сколько дней прошло?"),
            ("По П-17/2024 вернули заказ?", "У вас есть копия накладной за этот день?"),
            ("А какая будет неустойка?", ASK),
            ("Имеется в виду П-17/2024 или ПТ-05/2023?", "Пришлите текст договора."),
        ]:
            with self.subTest(q=q):
                value = blocked(ask)
                self.assertIs(route_document_request(value, q), value)

    def test_normal_route_is_not_rewritten(self):
        value=valid_result()
        self.assertIs(route_document_request(value, QUESTION), value)
