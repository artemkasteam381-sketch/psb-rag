"""Проверенный E -> читаемый ответ, цитаты и ссылки на неизменённые фрагменты."""

from datetime import datetime, timezone
import hashlib
import re

from answer_generator import compact, validate_context
from answer_schema import require, strict_json, validate_draft
from evidence import checked_input, check_calculation, number_issues
from penalty import METHOD as CALCULATOR
from contract_lookup import METHOD as CATALOG, check_absence
from semantic import candidate_key, decision, read_review, validate_review


STATUS_LABELS = {
    "answered": "Полный ответ",
    "partial": "Частичный ответ",
    "insufficient_context": "Недостаточно сведений в переданных источниках",
    "needs_clarification": "Требуется уточнение",
}
NOT_READY = {
    "validation_failed": "Не удалось сформировать ответ, прошедший проверку.",
    "review_required": "Ответ ожидает ручной проверки.",
    "checker_error": "Проверку ответа не удалось завершить.",
    "repair_error": "Исправление ответа не удалось завершить.",
    "input_error": "Не удалось проверить согласованность входных данных.",
    "upstream_not_ready": "Подготовка ответа не завершена.",
}


def checked_e(report, draft=None, original_c=None):
    require(report.get("schema_version") == "block-e-v1", "Нужен полный отчёт block-e-v1.")
    require(report.get("state") == "passed" and report.get("next_step") == "F", "E не разрешил переход к F.")
    for key in ("request_id", "conversation_id", "source_message_id", "question", "created_at", "context_sha256"):
        require(isinstance(report.get(key), str) and bool(report[key].strip()), "В E отсутствует " + key)
    require(re.fullmatch(r"[a-f0-9]{64}", report["context_sha256"]) is not None, "Неверный хеш контекста E.")
    chunks, manifest = report.get("source_fragments"), report.get("source_manifest")
    # Повторно используем проверку полного списка, уникальности ID и хешей из D.
    payload = {"question": report["question"], "source_fragments": chunks}
    if "catalog_input" in report:
        payload = report["catalog_input"]
        require(isinstance(payload, dict) and "contract_lookup" in payload and
                payload.get("question") == report["question"] and chunks == [] and
                hashlib.sha256(compact(payload).encode("utf-8")).hexdigest() == report["context_sha256"],
                "Не совпадает сохранённый вход проверки каталога.")
    validate_context({"generator_input": payload, "generator_input_json": compact(payload),
                      "source_fragments": chunks, "source_manifest": manifest})
    for chunk, entry in zip(chunks, manifest):
        metadata = chunk.get("metadata", {})
        require(isinstance(metadata, dict), "Неверные метаданные фрагмента.")
        require(all(entry.get(key) == chunk[key] for key in ("document", "section")), "Реквизиты источника отличаются от манифеста E.")
        require(entry.get("version_id") == metadata.get("version_id"), "Редакция источника отличается от манифеста E.")
    answer = validate_draft(compact(report.get("verified_answer")), chunks)
    require(not number_issues(answer), "Обнаружено числовое расхождение в ответе E.")
    checks = report.get("checks")
    require(isinstance(checks, list) and bool(checks) and isinstance(checks[-1], dict), "В E отсутствует журнал проверок.")
    last = checks[-1]
    require(last.get("verdict") == "pass" and last.get("formal") == "pass" and
            last.get("formal_backend") in ("python", "guardrails") and
            last.get("numbers") == "no_conflict_detected" and not last.get("issues") and not report.get("issues"),
            "Последняя попытка не прошла все проверки E.")
    attempt = report.get("generation_attempts")
    require(type(attempt) is int and attempt in (1, 2) and type(last.get("generation_attempt")) is int and
            last["generation_attempt"] == attempt,
            "Нарушена связь проверки E с попыткой генерации.")
    require(isinstance(last.get("candidate_sha256"), str) and
            re.fullmatch(r"[a-f0-9]{64}", last["candidate_sha256"]) is not None, "Отсутствует хеш проверенного кандидата.")
    semantic = last.get("semantic")
    require(isinstance(semantic, dict) and semantic.get("state") == "pass" and
            semantic.get("method") in ("manual", "qwen", CALCULATOR, CATALOG), "Смысловая проверка не завершена.")
    review = validate_review(semantic.get("review"), answer, chunks)
    require(decision(review)[0] == "pass", "Рецензия E содержит непройденную проверку.")
    if "catalog_input" in report or semantic["method"] == CATALOG or "contract_lookup" in last:
        require("catalog_input" in report and last.get("contract_lookup") == "verified"
                and attempt == 1 and last["candidate_sha256"] == candidate_key(payload, answer),
                "Нет подтверждённой проверки каталога для этого ответа.")
        expected = check_absence(payload, answer)
        if semantic["method"] == CATALOG:
            require(expected == review and semantic.get("input_sha256") == last["candidate_sha256"],
                    "Проверка каталога относится к другому ответу.")
    if semantic["method"] == CALCULATOR or last.get("calculation") is not None:
        require(attempt == 1 and last.get("calculation") == "verified_in_kopecks",
                "Нет проверки расчёта в копейках.")
        expected = check_calculation(report["question"], chunks, answer)
        if semantic["method"] == CALCULATOR:
            require(expected == review and semantic.get("input_sha256") == last["candidate_sha256"],
                    "Проверка расчёта относится к другому ответу.")
    if semantic["method"] == "qwen":
        require(isinstance(semantic.get("model"), str) and bool(semantic["model"].strip()), "Не указана модель проверки E.")
        require(read_review(semantic, answer, chunks) == review, "Рецензия отличается от сырого ответа проверяющего.")
        require(semantic.get("input_sha256") == last["candidate_sha256"], "Рецензент проверял другой вход.")
    binding = "e_snapshot"
    if draft is not None:
        context, _ = checked_input(draft, original_c)
        require((draft.get("generation_method") == CALCULATOR) == (last.get("calculation") is not None),
                "В D и E разные способы расчёта.")
        require((draft.get("generation_method") == CATALOG) == ("catalog_input" in report),
                "В D и E разные результаты проверки каталога.")
        for key in ("request_id", "conversation_id", "source_message_id", "context_sha256"):
            require(draft.get(key) == report[key], "E и D относятся к разным запросам.")
        require(context["question"] == report["question"] and context["source_fragments"] == chunks and
                draft["source_manifest"] == manifest, "Источники или вопрос E отличаются от D.")
        require(last.get("candidate_sha256") == candidate_key(context, answer), "Ответ E отличается от проверенного кандидата.")
        repair = report.get("repair")
        if isinstance(repair, dict) and repair.get("state") == "generated":
            require(len(draft["attempts"]) == 1 and attempt == 2, "Счётчик исправления E расходится с исходным D.")
            candidate = strict_json(repair["raw_response"])
        else:
            require(len(draft["attempts"]) == attempt, "Счётчик генераций E расходится с D.")
            candidate = draft["draft"]
        require(candidate == answer, "Итог E отличается от последней генерации D.")
        binding = "d_and_e"
    return answer, last, binding


def make_final(report, *, draft=None, original_c=None, origin=None, demo=False):
    require(isinstance(report, dict) and report.get("schema_version") == "block-e-v1", "Нужен JSON-отчёт block-e-v1.")
    result = {"schema_version": "block-f-v1", "created_at": datetime.now(timezone.utc).isoformat(),
              "e_origin": origin, "e_state": report.get("state"), "next_step": report.get("next_step"),
              "demo": demo, "state": "blocked", "answer": None, "sources": [], "checks": None,
              "text": "", "issues": report.get("issues", []), "publication": {"state": "not_saved"}}
    result.update({key: report.get(key) for key in ("request_id", "conversation_id", "source_message_id", "question")})
    if report.get("state") != "passed":
        result["text"] = NOT_READY.get(report.get("state"), "Отсутствует завершённая проверка ответа.")
        if report.get("d_state") == "upstream_needs_clarification" and report.get("issues"):
            result.update(state="clarification", text=report["issues"][0])
        return result
    try:
        answer, last, binding = checked_e(report, draft, original_c)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        result.update(state="input_error", text=NOT_READY["input_error"], issues=[str(exc)])
        return result
    by_id = {chunk["id"]: chunk for chunk in report["source_fragments"]}
    cited = [citation["chunk_id"] for claim in answer["claims"] for citation in claim["citations"]]
    order = list(dict.fromkeys([*cited, *by_id]))
    sources = []
    for number, identifier in enumerate(order, 1):
        chunk = by_id[identifier]
        digest = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        sources.append(dict(chunk, number=number, text_sha256=digest,
                            relative_path=f"sources/{number:02d}-{digest[:12]}.txt"))
    semantic = last["semantic"]
    checks = {"formal_backend": last["formal_backend"], "formal": last["formal"], "numbers": last["numbers"],
              "semantic_method": semantic["method"], "judge_model": semantic.get("model"),
              "semantic": semantic["state"], "coverage": semantic["review"]["coverage"]["verdict"],
              "status": semantic["review"]["status"]["verdict"], "candidate_sha256": last["candidate_sha256"],
              "generation_attempts": report["generation_attempts"], "input_binding": binding}
    result.update(state="ready", answer=answer, sources=sources, checks=checks, next_step="display")
    if last.get("coverage_rule"):
        checks["coverage_rule"] = last["coverage_rule"]
    if report.get("generation_method"):
        checks["generation_method"] = report["generation_method"]
    if "catalog_input" in report:
        lookup = report["catalog_input"]["contract_lookup"]
        result["contract_lookup"] = {"number": lookup["number"], "found": False,
                                     "documents_checked": lookup["index"]["documents"],
                                     "documents_sha256": lookup["index"]["documents_sha256"]}
    result["text"] = render(result)
    result["publication_hash"] = hashlib.sha256(compact({
        "request": [result[key] for key in ("conversation_id", "request_id", "source_message_id", "question")],
        "answer": answer, "sources": report["source_fragments"]}).encode("utf-8")).hexdigest()
    return result


def markdown_text(text):
    # Выводы и цитаты остаются буквальным текстом, включая похожие на разметку команды.
    return re.sub(r"([\\`*_{}\[\]<>#!|~+\-])", r"\\\1", text)


def render(report, *, markdown=False):
    if report["state"] != "ready":
        return report["text"] + "\n"
    answer, sources = report["answer"], report["sources"]
    by_id = {source["id"]: source for source in sources}
    escape = markdown_text if markdown else str
    if report.get("contract_lookup"):
        return escape(answer["missing_information"][0]) + "\n"
    lines = [STATUS_LABELS[answer["status"]], ""]
    for claim in answer["claims"]:
        references = []
        for citation in claim["citations"]:
            source = by_id[citation["chunk_id"]]
            reference = f"[{source['number']}]"
            if markdown:
                reference += f"({source['relative_path']})"
            references.append(reference)
        lines.extend([escape(claim["text"]) + " " + " ".join(dict.fromkeys(references)), ""])
        for citation in claim["citations"]:
            source = by_id[citation["chunk_id"]]
            lines.append(f"Цитата [{source['number']}]")
            if markdown:
                lines.extend("> " + escape(line) for line in citation["quote"].splitlines())
            else:
                lines.append("«" + citation["quote"] + "»")
            lines.append("")
    if answer["missing_information"]:
        lines.extend(["Недостающие сведения", ""])
        lines.extend("- " + escape(item) for item in answer["missing_information"])
        lines.append("")
    if answer["clarifying_question"]:
        lines.extend([escape(answer["clarifying_question"]), ""])
    lines.extend(["Переданные источники", ""])
    for source in sources:
        label = f"[{source['number']}]"
        if markdown:
            label += f"({source['relative_path']})"
        section = source["section"].removeprefix(source["document"] + ", ")
        caption = source["document"] if section == source["document"] else source["document"] + " — " + section
        lines.append(label + " " + escape(caption))
        lines.extend(["", "ID " + escape(source["id"]), ""])
    return "\n".join(lines).rstrip() + "\n"


def verification_label(report):
    checks = report["checks"]
    formal = "Guardrails AI" if checks["formal_backend"] == "guardrails" else "Python"
    if checks["semantic_method"] == CATALOG:
        return f"Номер проверен по всей загруженной базе. Документов проверено — {report['contract_lookup']['documents_checked']}."
    if checks["semantic_method"] == CALCULATOR:
        return f"Формат и цитата — {formal}. Расчёт по пункту повторно проверен в Python в копейках."
    semantic = "ручная рецензия" if checks["semantic_method"] == "manual" else "модель " + checks["judge_model"]
    note = ("Второй черновик собран из найденных пунктов. "
            if checks.get("generation_method") == "clause_extraction" else "")
    return note + f"Формат и цитаты — {formal}. Поддержка источниками, полнота и статус — {semantic}."
