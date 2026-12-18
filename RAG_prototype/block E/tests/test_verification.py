"""Проверки E на точном формате D. Ответы модели задаются явно."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from app import load_blocks

B = Path(os.environ.get("BLOCK_B_DIR", HERE.parent / "block B")).resolve()
D = Path(os.environ.get("BLOCK_D_DIR", HERE.parent / "block D")).resolve()
http = load_blocks(B, D)
from answer_generator import compact
from answer_schema import strict_json
from evidence import digest, number_issues
from examples import CASES, example_report
from repair import repair_once
from semantic import candidate_key
from verification import check_candidate, verify


def fixture(name="rent"):
    return example_report(name, D, http, "test-model")


def positive_review(answer):
    ok = {"verdict": "pass", "reason": "Заявленные части и статус согласованы с условиями задачи.", "evidence": []}
    return {"claim_checks": [{"index": i, "verdict": "supported", "reason": "Условие указано в цитате.",
                              "evidence": [c["citations"][0]]} for i, c in enumerate(answer["claims"], 1)],
            "coverage": deepcopy(ok), "status": deepcopy(ok)}


class Stub:
    def __init__(self, *items, window=16384):
        self.settings = http.Settings(model="test-model", num_ctx=window, num_predict=1024)
        self.items = iter(items)
        self.calls = []

    def chat(self, messages, schema):
        self.calls.append((deepcopy(messages), schema))
        item = next(self.items)
        if isinstance(item, Exception):
            raise item
        return {"message": {"content": item if isinstance(item, str) else compact(item)}, "eval_count": 12}


class VerificationTests(unittest.TestCase):
    def test_all_examples_fit_d_and_early_checks(self):
        local_fail = {"wrong-amount", "wrong-deadline", "wrong-id", "wrong-quote"}
        for case in CASES:
            with self.subTest(case=case):
                judge = Stub()
                result = verify(fixture(case), mode="manual", judge=judge)
                self.assertEqual(result["state"], "validation_failed" if case in local_fail else "review_required")
                self.assertIsNone(result["verified_answer"])
                self.assertFalse(judge.calls)

    def test_exact_sources_and_answer_given_to_judge_without_test_label(self):
        d = fixture()
        original = deepcopy(d)
        judge = Stub(positive_review(d["draft"]))
        result = verify(d, judge=judge)
        self.assertEqual(result["verified_answer"], original["draft"])
        self.assertEqual(result["next_step"], "F")
        messages, schema = judge.calls[0]
        self.assertEqual(strict_json(messages[1]["content"]), {"context": d["input"], "draft": d["draft"]})
        self.assertIn("claim_checks", schema["properties"])
        self.assertEqual(d, original)

    def test_statuses_with_fewer_or_zero_claims_may_pass(self):
        for case in ("partial", "insufficient", "ambiguous"):
            with self.subTest(case=case):
                d = fixture(case)
                judge = Stub(positive_review(d["draft"]))
                result = verify(d, judge=judge)
                self.assertEqual(result["state"], "passed")
                self.assertEqual(result["verified_answer"]["status"], d["draft"]["status"])
                self.assertEqual(len(judge.calls), 1)

    def test_false_refusal_and_missing_part_get_negative_semantic_verdict(self):
        for case, section in (("false-refusal", "status"), ("missing-part", "coverage")):
            with self.subTest(case=case):
                d = fixture(case)
                review = positive_review(d["draft"])
                review[section] = {"verdict": "fail", "reason": "Пункт 3.2 прямо отвечает на вопрос о сроке.",
                                   "evidence": [{"chunk_id": d["source_fragments"][0]["id"], "quote": "не позднее 5-го числа текущего месяца."}]}
                result = verify(d, judge=Stub(review))
                self.assertEqual((result["state"], result["next_step"]), ("validation_failed", "retry_D"))
                self.assertIsNone(result["verified_answer"])

    def test_reviewer_must_link_support_to_the_citation_of_that_claim(self):
        d = fixture()
        review = positive_review(d["draft"])
        review["claim_checks"][0]["evidence"] = review["claim_checks"][1]["evidence"]
        result = verify(d, judge=Stub(review))
        self.assertEqual(result["state"], "checker_error")
        self.assertIsNone(result["verified_answer"])

    def test_reviewer_can_find_wrong_vat_or_edition_despite_exact_d_quotes(self):
        for case in ("wrong-vat", "wrong-edition"):
            with self.subTest(case=case):
                d = fixture(case)
                review = positive_review(d["draft"])
                conflict = d["source_fragments"][0 if case == "wrong-vat" else 1]
                quote = ("включая НДС." if case == "wrong-vat" else
                         next(s for s in conflict["text"].splitlines() if s.startswith("2.3.")))
                review["claim_checks"][0].update(verdict="contradicted", reason="Условие расходится с указанным положением.",
                    evidence=[{"chunk_id": conflict["id"], "quote": quote}])
                result = verify(d, judge=Stub(review))
                self.assertEqual(result["state"], "validation_failed")
                self.assertEqual(result["checks"][0]["formal"], "pass")
                self.assertEqual(result["checks"][0]["semantic"]["state"], "fail")

    def test_reviewer_cannot_invent_a_counterexample_or_omit_a_claim(self):
        d = fixture()
        for change in ("missing", "repeat", "id", "quote", "no_evidence", "empty_reason", "bad_index", "duplicate_json_key"):
            with self.subTest(change=change):
                review = positive_review(d["draft"])
                row = review["claim_checks"][0]
                if change == "missing":
                    review["claim_checks"].pop()
                elif change == "repeat":
                    row["index"] = 2
                elif change == "id":
                    row["evidence"] = [{"chunk_id": "invented", "quote": "3."}]
                elif change == "quote":
                    row["verdict"] = "contradicted"
                    row["evidence"] = [{"chunk_id": d["source_fragments"][0]["id"], "quote": "10-го числа"}]
                elif change == "no_evidence":
                    row.update(verdict="contradicted", evidence=[])
                elif change == "empty_reason":
                    row["reason"] = " "
                elif change == "bad_index":
                    row["index"] = True
                else:
                    review = '{"coverage":{},"coverage":{}}'
                repair = Stub()
                result = verify(d, judge=Stub(review), repair_client=repair)
                self.assertEqual(result["state"], "checker_error")
                self.assertFalse(repair.calls)

    def test_uncertain_requires_human_even_if_other_checks_pass(self):
        d = fixture()
        review = positive_review(d["draft"])
        review["coverage"]["verdict"] = "uncertain"
        result = verify(d, judge=Stub(review), repair_client=Stub())
        self.assertEqual(result["state"], "review_required")
        self.assertIn("review_packet", result)
        packet = result["review_packet"]
        packet["review"] = positive_review(d["draft"])
        self.assertEqual(verify(d, mode="manual", human_review=packet)["state"], "passed")

    def test_manual_review_bound_to_context_and_candidate(self):
        d = fixture()
        packet = {"candidate_sha256": candidate_key(d["input"], d["draft"]), "review": positive_review(d["draft"])}
        self.assertEqual(verify(d, mode="manual", human_review=packet)["state"], "passed")
        self.assertEqual(verify(fixture("partial"), mode="manual", human_review=packet)["state"], "checker_error")
        self.assertEqual(verify(d, mode="manual", human_review=dict(packet, context={}))["state"], "checker_error")

    def test_tampered_manifest_input_or_raw_stops_before_review(self):
        for change in ("source", "hash", "version", "title", "history", "raw", "attempt"):
            d = deepcopy(fixture())
            if change == "source":
                d["source_fragments"][0]["text"] += "x"
            elif change == "hash":
                d["source_manifest"][0]["text_sha256"] = "changed"
            elif change == "version":
                d["source_manifest"][0]["version_id"] = "new"
            elif change == "title":
                d["source_manifest"][0]["document"] = "другой договор"
            elif change == "history":
                d["input"]["history"].append({"role": "user", "content": "другой вопрос"})
            elif change == "raw":
                d["attempts"][-1]["raw_response"] = "{}"
            else:
                d["attempts"][0]["number"] = True
            with self.subTest(change=change):
                result = verify(d, judge=Stub(), repair_client=Stub())
                self.assertEqual(result["state"], "input_error")
                self.assertFalse(result["checks"])

    def test_original_c_supports_alternate_wire_serialization_and_rejects_wrong_turn(self):
        d = fixture()
        c = strict_json((D / "examples" / "rent_context.json").read_text(encoding="utf-8"))
        c["generator_input_json"] = json.dumps(c["generator_input"], ensure_ascii=False, indent=2)
        d["context_sha256"] = digest(c["generator_input_json"])
        self.assertEqual(verify(d, mode="manual")["state"], "input_error")
        self.assertEqual(verify(d, mode="manual", original_c=c)["state"], "review_required")
        c["request_id"] = "another"
        self.assertEqual(verify(d, mode="manual", original_c=c)["state"], "input_error")

    def test_formal_rejects_duplicate_keys_status_contradictions_and_extra_fields(self):
        d = fixture()
        for raw in (compact(dict(d["draft"], status="insufficient_context")), compact(dict(d["draft"], extra=0)),
                    '{"status":"answered","status":"partial"}', "NaN", "```json\n{}\n```"):
            check, answer = check_candidate(raw, d["input"], guardrails=False, mode="manual", judge=None, human_review=None)
            self.assertEqual(check["formal"], "fail")
            self.assertIsNone(answer)

    def test_technical_failure_and_budget_have_no_repair(self):
        d = fixture()
        for client in (Stub(RuntimeError("Ollama недоступна")), Stub(window=2048), Stub("invalid JSON")):
            repair = Stub()
            result = verify(d, judge=client, repair_client=repair)
            self.assertEqual(result["state"], "checker_error")
            self.assertFalse(repair.calls)
            if client.settings.num_ctx == 2048:
                self.assertFalse(client.calls)

    def test_calculation_and_equivalent_number_format_do_not_trigger_local_comparison(self):
        d = fixture()
        claim = d["draft"]["claims"][0]
        claim["text"] = "За два месяца: 450 000 × 2 = 900 000 рублей."
        self.assertEqual(number_issues(d["draft"]), [])
        claim["text"] = "Арендная плата составляет 450\u202f000,00 рублей в месяц."
        self.assertEqual(number_issues(d["draft"]), [])

    def test_nonready_d_never_reopens_retrieval_or_generates(self):
        for state in ("no_context", "generation_error", "upstream_needs_clarification", "input_too_long"):
            d = dict(fixture(), state=state, draft=None)
            result = verify(d, judge=Stub(), repair_client=Stub())
            self.assertEqual((result["state"], result["next_step"]), ("upstream_not_ready", "upstream"))

    @unittest.skipUnless(importlib.util.find_spec("guardrails"), "Необязательный пакет Guardrails")
    def test_real_guardrails_adapter_accepts_and_rejects_with_matching_local_rules(self):
        for case, expected in (("partial", "review_required"), ("wrong-quote", "validation_failed")):
            self.assertEqual(verify(fixture(case), mode="manual", guardrails=True)["state"], expected)


class RepairTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ledger = Path(directory.name) / "repairs.sqlite3"
        self.bad = fixture("wrong-amount")
        self.good = fixture()["draft"]

    def test_single_repair_preserves_context_and_survives_rerun(self):
        repair = Stub(self.good)
        judge = Stub(*[positive_review(self.good) for _ in range(2)])
        result = verify(self.bad, judge=judge, repair_client=repair, ledger_path=self.ledger)
        self.assertEqual(result["verified_answer"], self.good)
        messages, schema = repair.calls[0]
        payload = strict_json(messages[1]["content"])
        self.assertIn("900 000", payload.pop("validation_feedback"))
        self.assertEqual(payload, self.bad["input"])
        self.assertIn("claims", schema["properties"])
        self.assertEqual([c["verdict"] for c in result["checks"]], ["fail", "pass"])
        again = verify(self.bad, judge=judge, repair_client=repair, ledger_path=self.ledger)
        self.assertTrue(again["repair"]["cached"])
        self.assertEqual(len(repair.calls), 1)

    def test_second_failure_routes_to_g_even_for_malformed_repair(self):
        for malformed in ("{}", "not json", compact(self.bad["draft"])):
            with TemporaryDirectory() as tmp:
                result = verify(self.bad, judge=Stub(), repair_client=Stub(malformed), ledger_path=Path(tmp) / "r.db")
                self.assertEqual((result["state"], result["next_step"]), ("validation_failed", "G"))
                self.assertIsNone(result["verified_answer"])

    def test_semantic_rejection_repairs_then_requires_fresh_review(self):
        d = fixture("false-refusal")
        first = positive_review(d["draft"])
        first["status"].update(verdict="fail", reason="Пункты 3.1 и 3.2 дают сумму и срок.")
        judge = Stub(first, positive_review(self.good))
        repair = Stub(self.good)
        result = verify(d, judge=judge, repair_client=repair, ledger_path=self.ledger)
        self.assertEqual(result["state"], "passed")
        self.assertEqual(len(judge.calls), 2)
        self.assertEqual(len(repair.calls), 1)
        self.assertEqual(result["generation_attempts"], 2)
        self.assertIn("3.2", strict_json(repair.calls[0][0][1]["content"])["validation_feedback"])

    def test_second_original_attempt_leaves_no_automatic_repair(self):
        self.bad["attempts"].insert(0, {"number": 1, "raw_response": "{}"})
        self.bad["attempts"][-1]["number"] = 2
        result = verify(self.bad, judge=Stub(), repair_client=Stub(), ledger_path=self.ledger)
        self.assertEqual(result["next_step"], "G")
        self.assertFalse(self.ledger.exists())

    def test_defensible_refusal_does_not_trigger_regeneration(self):
        d = fixture("insufficient")
        result = verify(d, judge=Stub(positive_review(d["draft"])), repair_client=Stub(), ledger_path=self.ledger)
        self.assertEqual(result["verified_answer"]["status"], "insufficient_context")
        self.assertFalse(self.ledger.exists())

    def test_failed_transport_does_not_spend_a_third_call_on_restart(self):
        repair = Stub(RuntimeError("timeout"))
        for _ in range(2):
            result = verify(self.bad, judge=Stub(), repair_client=repair, ledger_path=self.ledger)
            self.assertEqual(result["state"], "repair_error")
            self.assertEqual(result["generation_attempts"], 2)
        self.assertEqual(len(repair.calls), 1)

    def test_budget_refusal_consumes_no_slot(self):
        result = verify(self.bad, judge=Stub(), repair_client=Stub(window=2048), ledger_path=self.ledger)
        self.assertEqual(result["state"], "repair_error")
        self.assertEqual(result["generation_attempts"], 1)
        self.assertFalse(self.ledger.exists())

    def test_manual_reviewer_can_finish_cached_correction_later(self):
        first = verify(self.bad, mode="manual", repair_client=Stub(self.good), ledger_path=self.ledger)
        self.assertEqual(first["state"], "review_required")
        packet = first["review_packet"]
        packet["review"] = positive_review(self.good)
        later = verify(self.bad, mode="manual", human_review=packet, ledger_path=self.ledger)
        self.assertEqual(later["state"], "passed")
        self.assertTrue(later["repair"]["cached"])

    def test_simultaneous_repairs_use_one_d_call(self):
        entered, release = Event(), Event()
        class Blocking(Stub):
            def chat(inner, messages, schema):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test timeout")
                return super().chat(messages, schema)
        client = Blocking(self.good)
        args = (self.bad, self.bad["input"], ["исправить сумму"], client, self.ledger)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(repair_once, *args)
            self.assertTrue(entered.wait(5))
            try:
                self.assertEqual(repair_once(*args)["state"], "reserved")
            finally:
                release.set()
            self.assertEqual(first.result()["state"], "generated")
        self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()
