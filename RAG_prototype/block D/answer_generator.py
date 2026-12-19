"""Контекст C -> расчёт по пункту или Qwen -> структурированный черновик D.

Клиент Ollama передаётся явно; CLI использует существующий клиент блока B.
Модуль не публикует ответы в историю и не выполняет смысловую проверку E.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from answer_schema import ANSWER_SCHEMA, SCHEMA_VERSION, AnswerValidationError, require, strict_json, validate_draft
from penalty import METHOD as CALCULATOR, calculate
from contract_lookup import METHOD as CATALOG, absence_answer, validate_absence
from clause_support import METHOD as EXTRACT, make_plan


PROMPT_PATH = Path(__file__).with_name("system_prompt.txt")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def system_message():
    return PROMPT_PATH.read_text(encoding="utf-8") + compact(ANSWER_SCHEMA)


def validate_context(context_report):
    """Не допускаем расхождения между контекстом генератора и списком источников."""
    require(isinstance(context_report, dict), "Нужен JSON-отчёт блока C")
    payload, chunks = context_report.get("generator_input"), context_report.get("source_fragments")
    require(isinstance(payload, dict) and isinstance(chunks, list), "В C нет подготовленного контекста")
    require(isinstance(payload.get("question"), str) and bool(payload["question"].strip()), "Нет исходного вопроса")
    require(payload.get("source_fragments") == chunks, "Списки источников C и generator_input расходятся")
    if "contract_lookup" in payload:
        validate_absence(payload)
    else:
        require(bool(chunks), "В C нет подготовленного контекста")
    serialized = context_report.get("generator_input_json")
    require(isinstance(serialized, str) and strict_json(serialized) == payload,
            "generator_input_json не совпадает с generator_input")
    identifiers = []
    for chunk in chunks:
        require(isinstance(chunk, dict), "Некорректный фрагмент C")
        for key in ("id", "document", "section", "text"):
            require(isinstance(chunk.get(key), str) and bool(chunk[key].strip()), "Неполный фрагмент C")
        require(chunk["id"] not in identifiers, "Повтор ID в окончательном контексте C")
        identifiers.append(chunk["id"])
    manifest = context_report.get("source_manifest")
    require(isinstance(manifest, list) and len(manifest) == len(chunks), "Нет полного манифеста C")
    require([entry.get("id") for entry in manifest if isinstance(entry, dict)] == identifiers, "ID манифеста C расходятся с контекстом")
    for chunk, entry in zip(chunks, manifest):
        require(entry.get("text_sha256") == hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest(),
                "Текст источника не соответствует хешу C")
    # Независимый снимок; исходный отчёт не изменяется при повторе генерации.
    return strict_json(compact(payload)), serialized


def generate_answer(context_report, client):
    """Не более двух кандидатов. Извлечённый из пунктов кандидат также проверяет E."""
    started = perf_counter()
    settings = client.settings
    report = {
        "schema_version": SCHEMA_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "request_id": context_report.get("request_id"), "conversation_id": context_report.get("conversation_id"),
        "source_message_id": context_report.get("source_message_id"), "c_state": context_report.get("state"),
        "context_origin": context_report.get("origin", context_report.get("b_origin", "block_c")),
        "settings": asdict(settings), "generation_options": {"temperature": 0, "seed": 42},
        "prompt_sha256": hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest(),
        "schema_sha256": hashlib.sha256(compact(ANSWER_SCHEMA).encode()).hexdigest(),
        "state": "pending", "draft": None, "error": None, "attempts": [],
        "checks": {"schema": False, "source_ids": False, "literal_quotes": False, "semantic_support": "not_checked"},
        "source_fragments": [], "input": None, "context_warnings": context_report.get("warnings", []),
    }

    def finish(state, error=None):
        report.update(state=state, error=error, elapsed_seconds=round(perf_counter() - started, 4))
        return report

    if context_report.get("state") == "needs_clarification":
        report["clarifying_question"] = context_report.get("clarifying_question")
        return finish("upstream_needs_clarification")
    if context_report.get("state") == "retrieval_empty":
        return finish("no_context", "C не получил фрагменты для ответа. Это не утверждение об отсутствии ответа во всём корпусе.")
    if context_report.get("state") != "ready":
        return finish("upstream_error", "Блок C не готов: " + str(context_report.get("error") or context_report.get("state")))
    try:
        payload, user_content = validate_context(context_report)
    except (ValueError, TypeError, KeyError) as error:
        return finish("input_error", str(error))
    report.update(input=payload, source_fragments=payload["source_fragments"],
                  source_manifest=context_report["source_manifest"],
                  context_sha256=hashlib.sha256(user_content.encode("utf-8")).hexdigest())
    if "contract_lookup" in payload:
        method, local_draft = CATALOG, absence_answer(payload)
    else:
        method, local_draft = CALCULATOR, calculate(payload["question"], payload["source_fragments"])
    if local_draft is not None:
        raw = compact(local_draft)
        report["generation_method"] = method
        report["attempts"].append({"number": 1, "method": method, "raw_response": raw})
        try:
            report["draft"] = validate_draft(raw, payload["source_fragments"])
        except AnswerValidationError as exc:
            return finish("validation_failed", str(exc))
        report["checks"].update(schema=True, source_ids=True, literal_quotes=True)
        return finish("draft_ready")
    report["generation_method"] = "qwen"
    plan = make_plan(payload)
    if plan:
        report["coverage_rule"] = plan.subject
    system = system_message()
    feedback = None
    for number in (1, 2):
        if number == 2 and plan:
            # Не исправляем цифры, ID или текст внутри ответа модели. Заново
            # строим кандидат только из данных C, сохраняя первую попытку.
            raw = compact(plan.extract())
            report["attempts"].append(dict(number=number, method=EXTRACT, raw_response=raw))
            report["generation_method"] = EXTRACT
            try:
                draft = validate_draft(raw, payload["source_fragments"])
                issue = plan.issue(draft)
                require(not issue, issue)
            except AnswerValidationError as error:
                return finish("validation_failed", str(error))
            report["draft"] = draft
            report["checks"].update(schema=True, source_ids=True, literal_quotes=True)
            return finish("draft_ready")
        if feedback is not None:
            user_content = compact(dict(payload, validation_feedback=feedback))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
        system_bound, input_bound = len(system.encode("utf-8")), len(user_content.encode("utf-8"))
        total = system_bound + input_bound + settings.num_predict + 128
        budget = {"method": "utf8_byte_bound", "system_and_schema_bound": system_bound, "input_bound": input_bound,
                  "answer_reserve": settings.num_predict, "framing_reserve": 128,
                  "total_bound": total, "context_window": settings.num_ctx}
        report["budget"] = budget
        if total > settings.num_ctx:
            return finish("input_too_long", (
                f"Полный запрос D и резерв ответа превышают окно: {total} > {settings.num_ctx}. "
                "Источники и история не обрезаны. Пересобери C с большим prompt-reserve либо увеличь --num-ctx."
            ))
        attempt = {"number": number, "budget": budget}
        attempt_start = perf_counter()
        try:
            response = client.chat(messages, ANSWER_SCHEMA)
        except (RuntimeError, OSError) as error:
            attempt.update(elapsed_seconds=round(perf_counter() - attempt_start, 4), error=str(error), error_type=type(error).__name__)
            report["attempts"].append(attempt)
            return finish("generation_error", str(error))
        attempt.update(elapsed_seconds=round(perf_counter() - attempt_start, 4), raw_response=response["message"]["content"],
                       metrics={key: response[key] for key in ("model", "done_reason", "total_duration", "load_duration",
                                "prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration") if key in response})
        report["attempts"].append(attempt)
        try:
            draft = validate_draft(attempt["raw_response"], payload["source_fragments"])
            if plan:
                issue = plan.issue(draft)
                require(not issue, issue)
        except AnswerValidationError as error:
            feedback = str(error)
            attempt["validation_error"] = str(error)
            report.update(state="validation_failed", error=str(error))
            if feedback == "clarifying_question должен быть null":
                feedback += (". Для ответа поставь JSON null без кавычек. Если вопрос действительно "
                             "неоднозначен, выбери needs_clarification с claims=[] и укажи, чего не хватает.")
        else:
            report["draft"] = draft
            report["checks"].update(schema=True, source_ids=True, literal_quotes=True)
            return finish("draft_ready")
    return finish("validation_failed", report["error"])


def display_answer(report, *, as_json=False):
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print("\nБлок D:", report["state"])
    if report["state"] == "upstream_needs_clarification":
        print("Уточнение B:", report.get("clarifying_question"))
        return
    if report["state"] != "draft_ready":
        print(report["error"])
        return
    answer = report["draft"]
    print("Черновик ответа; статус:", answer["status"])
    by_id = {chunk["id"]: chunk for chunk in report["source_fragments"]}
    for claim in answer["claims"]:
        print("\n" + claim["text"])
        for citation in claim["citations"]:
            chunk = by_id[citation["chunk_id"]]
            print(f"  Источник: {chunk['document']} — {chunk['section']} [{chunk['id']}]")
            print("  Цитата: «" + citation["quote"] + "»")
    if answer["missing_information"]:
        print("\nНедостающие сведения:")
        for missing in answer["missing_information"]:
            print(" -", missing)
    if answer["clarifying_question"]:
        print("Уточнение:", answer["clarifying_question"])
    print("\nФормат, ID и дословные цитаты проверены. Смысловую поддержку выводов предстоит проверить в E.")
    if report.get("generation_method") == CATALOG:
        print("Номер проверен по каталогу документов.")
    elif report.get("generation_method") == CALCULATOR:
        print("Расчёт выполнен в Python по найденному пункту.")
    elif report.get("generation_method") == EXTRACT:
        print("После проверки первого ответа собран второй черновик из найденных пунктов.")
    else:
        print(f"Вызовов модели: {len(report['attempts'])}; время: {report['elapsed_seconds']:.2f} с.")
