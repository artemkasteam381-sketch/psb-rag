"""Блок E: проверка одного отчёта D, повтор и переходы к следующим блокам."""

from datetime import datetime, timezone
from time import perf_counter
import sqlite3

from answer_schema import AnswerValidationError, SCHEMA_VERSION, strict_json
from evidence import checked_input, check_calculation, formal_check, number_issues
from penalty import METHOD as CALCULATOR
from contract_lookup import METHOD as CATALOG, check_absence
from clause_support import METHOD as EXTRACT, make_plan
from repair import existing_repair, repair_once
from semantic import ask_reviewer, candidate_key, decision, review_form, validate_review


def check_candidate(raw, payload, *, guardrails, mode, judge, human_review, calculation=False):
    sources = payload["source_fragments"]
    check = {"formal_backend": "guardrails" if guardrails else "python", "formal": "not_run",
             "numbers": "not_run", "semantic": {"method": mode, "state": "not_run"}, "issues": []}

    def end(verdict, issues, answer=None):
        check.update(verdict=verdict, issues=issues)
        return check, answer

    try:
        answer = formal_check(raw, sources, guardrails)
    except AnswerValidationError as exc:
        check["formal"] = "fail"
        return end("fail", [str(exc)])
    except Exception as exc:
        # Сбой внешнего backend отличается от решения о невалидности ответа.
        check["formal"] = "error"
        return end("error", [str(exc)])
    check["formal"] = "pass"
    check["candidate_sha256"] = candidate_key(payload, answer)
    issues = number_issues(answer)
    check["numbers"] = "conflict" if issues else "no_conflict_detected"
    if issues:
        return end("fail", issues)
    plan = make_plan(payload)
    if plan is not None:
        check["coverage_rule"] = plan.subject
        issue = plan.issue(answer)
        if issue:
            return end("fail", [issue])
    record = check["semantic"]
    catalog = "contract_lookup" in payload
    if catalog:
        try:
            catalog_review = check_absence(payload, answer)
        except ValueError as exc:
            return end("fail", [str(exc)])
        check["contract_lookup"] = "verified"
    if calculation:
        try:
            arithmetic_review = check_calculation(payload["question"], sources, answer)
        except ValueError as exc:
            check["numbers"] = "conflict"
            return end("fail", [str(exc)])
        check["calculation"] = "verified_in_kopecks"
    if mode == "manual" and human_review is None:
        record["state"] = "pending"
        return end("uncertain", ["Нужна ручная рецензия."], answer)
    try:
        if mode == CATALOG and catalog:
            record["input_sha256"] = check["candidate_sha256"]
            review = catalog_review
        elif mode == CALCULATOR and calculation:
            record["input_sha256"] = check["candidate_sha256"]
            review = arithmetic_review
        elif mode == "manual":
            if not isinstance(human_review, dict) or human_review.get("candidate_sha256") != check["candidate_sha256"]:
                raise ValueError("Ручная рецензия относится к другому вопросу, набору источников или черновику.")
            if human_review.get("context", payload) != payload or human_review.get("draft", answer) != answer:
                raise ValueError("Текст в заполненной форме отличается от исходных данных рецензии.")
            review = human_review.get("review")
        elif mode == "qwen" and judge is not None:
            review = ask_reviewer(payload, answer, judge, record)
        else:
            raise ValueError("Не настроен смысловой рецензент.")
        review = validate_review(review, answer, sources)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        record["state"] = "error"
        return end("error", [str(exc)])
    record["review"] = review
    verdict, issues = decision(review)
    record["state"] = verdict
    return end(verdict, issues, answer)


def verify(d_report, *, judge=None, mode="qwen", human_review=None, guardrails=False,
           original_c=None, repair_client=None, ledger_path=None, prefer_calculator=True, prefer_catalog=True):
    started = perf_counter()
    report = {"schema_version": "block-e-v1", "created_at": datetime.now(timezone.utc).isoformat(),
              "checks": [], "repair": None, "verified_answer": None, "issues": [], "generation_attempts": 0}

    def finish(state, next_step, issues=()):
        report.update(state=state, next_step=next_step, issues=list(issues),
                      elapsed_seconds=round(perf_counter() - started, 4))
        return report

    if not isinstance(d_report, dict) or d_report.get("schema_version") != SCHEMA_VERSION:
        return finish("input_error", "check_input", ["Нужен полный отчёт block-d-v1."])
    report.update({key: d_report.get(key) for key in ("request_id", "conversation_id", "source_message_id", "context_sha256")})
    state = d_report.get("state")
    attempts = d_report.get("attempts")
    report.update(d_state=state, generation_attempts=len(attempts) if isinstance(attempts, list) else 0)
    if state != "draft_ready":
        message = d_report.get("error") or d_report.get("clarifying_question") or str(state)
        if state == "validation_failed" and report["generation_attempts"] == 2:
            return finish("validation_failed", "G", [message])
        return finish("upstream_not_ready", "upstream", [message])
    try:
        payload, raw = checked_input(d_report, original_c)
    except (ValueError, TypeError, KeyError) as exc:
        return finish("input_error", "check_input", [str(exc)])
    report["question"] = payload["question"]
    report["source_manifest"] = d_report["source_manifest"]
    if d_report.get("generation_method") == EXTRACT or attempts[-1].get("method") == EXTRACT:
        plan = make_plan(payload)
        if (not plan or len(attempts) != 2 or not attempts[0].get("validation_error")
                or attempts[-1].get("method") != EXTRACT or d_report.get("generation_method") != EXTRACT
                or d_report.get("coverage_rule") != plan.subject or plan.extract() != d_report["draft"]):
            return finish("input_error", "check_input", ["Не удалось подтвердить восстановление ответа по источникам."])
        report["generation_method"] = EXTRACT
    calculation = d_report.get("generation_method") == CALCULATOR
    catalog = "contract_lookup" in payload
    if catalog != (d_report.get("generation_method") == CATALOG):
        return finish("input_error", "check_input", ["Результат проверки каталога не связан с ответом D."])
    if catalog:
        if len(attempts) != 1 or attempts[0].get("method") != CATALOG:
            return finish("input_error", "check_input", ["Нарушена привязка к проверке каталога."])
        report["catalog_input"] = payload
        if mode == "qwen" and prefer_catalog:
            mode = CATALOG
    if calculation:
        if (len(attempts) != 1 or attempts[0].get("method") != CALCULATOR):
            return finish("input_error", "check_input", ["Нарушена привязка к попытке расчёта D."])
        if mode == "qwen" and prefer_calculator:
            mode = CALCULATOR
    # Человек может закончить рецензию исправления в другом запуске программы.
    if isinstance(human_review, dict) and human_review.get("candidate_sha256") != candidate_key(payload, d_report["draft"]):
        try:
            cached = existing_repair(d_report, ledger_path)
            if (not cached or cached["state"] != "generated" or
                    human_review.get("candidate_sha256") != candidate_key(payload, strict_json(cached["raw_response"]))):
                raise ValueError("Ручная рецензия относится к другому черновику.")
        except (ValueError, sqlite3.Error) as exc:
            return finish("checker_error", "check_reviewer", [str(exc)])
        raw = cached["raw_response"]
        report.update(repair=cached, generation_attempts=2)
    while True:
        check, answer = check_candidate(raw, payload, guardrails=guardrails, mode=mode, judge=judge,
                                        human_review=human_review, calculation=calculation)
        check["generation_attempt"] = report["generation_attempts"]
        report["checks"].append(check)
        issues = check["issues"]
        if check["verdict"] == "pass":
            report.update(verified_answer=answer, source_fragments=payload["source_fragments"])
            return finish("passed", "F")
        if check["verdict"] == "uncertain":
            form = review_form(payload, answer)
            report["review_packet"] = dict(form, context=payload, draft=answer)
            return finish("review_required", "human_review", issues)
        if check["verdict"] == "error":
            return finish("checker_error", "check_reviewer", issues)
        if calculation or catalog or report["generation_attempts"] >= 2:
            return finish("validation_failed", "G", issues)
        if repair_client is None:
            return finish("validation_failed", "retry_D", issues)
        try:
            attempt = repair_once(d_report, payload, issues, repair_client, ledger_path)
        except (ValueError, OSError, sqlite3.Error) as exc:
            return finish("repair_error", "check_repair", [str(exc), *issues])
        report["repair"] = attempt
        report["generation_attempts"] = 2
        if attempt["state"] != "generated":
            return finish("repair_error", "check_repair", [attempt["error"], *issues])
        raw = attempt["raw_response"]
        # Исправленный текст проходит все три уровня. Отзыв человека привязан к прежнему тексту.
        human_review = None
