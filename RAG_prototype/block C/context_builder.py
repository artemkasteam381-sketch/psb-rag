"""Блок C: выдача поиска -> окончательные фрагменты и вход генератора.

Не вызывает Qwen, не выбирает юридически применимую редакцию и не переписывает
текст источников. Для модели и валидатора возвращается один список фрагментов.
"""

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from time import perf_counter

from retrievers import RetrievalError, unpack_result


@dataclass(frozen=True)
class ContextSettings:
    context_window: int = 8192
    prompt_reserve: int = 1024
    answer_reserve: int = 1024
    framing_reserve: int = 128
    max_fragments: int = 12
    top_k: int = 5

    def __post_init__(self):
        values = asdict(self)
        if any(type(value) is not int or value < 1 for value in values.values()):
            raise ValueError("Параметры контекста должны быть положительными целыми числами")
        if self.prompt_reserve + self.answer_reserve + self.framing_reserve >= self.context_window:
            raise ValueError("В окне должен оставаться резерв для вопроса и фрагментов")


def canonical_chunk(value):
    if not isinstance(value, dict):
        raise RetrievalError("Фрагмент должен быть словарём")
    for field in ("id", "document", "section", "text"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise RetrievalError(f"Во фрагменте отсутствует непустое поле {field}")
    metadata, required = value.get("metadata", {}), value.get("required_ids", [])
    if not isinstance(metadata, dict) or not isinstance(required, list):
        raise RetrievalError("metadata должен быть словарём, required_ids — списком")
    if any(not isinstance(item, str) or not item.strip() for item in required):
        raise RetrievalError("required_ids должен содержать непустые ID")
    result = {key: value[key] for key in ("id", "document", "section", "text")}
    result.update(metadata=metadata, required_ids=sorted(set(required)))
    try:
        # Заодно делаем независимую копию: вызывающий код не меняет готовый снимок.
        return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ValueError, TypeError) as error:
        raise RetrievalError("Фрагмент содержит несериализуемые метаданные") from error


def _generator_chunk(chunk):
    return {key: chunk[key] for key in ("id", "document", "section", "text", "metadata")}


def payload_size(payload):
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def prepare_context(prepared, b_report, retriever, settings=None):
    """B и prepared должны относиться к одному запросу. Ошибка поиска не равна пустой выдаче."""
    settings = settings or ContextSettings()
    started = perf_counter()
    report = {
        "schema_version": "block-c-v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "request_id": prepared.get("request_id"), "conversation_id": prepared.get("conversation_id"),
        "source_message_id": prepared.get("current_message", {}).get("id"),
        "backend": getattr(retriever, "description", {"mode": "custom"}),
        "settings": asdict(settings), "state": "pending", "error": None,
        "b_origin": b_report.get("origin", "block_b"), "b_state": b_report.get("state"),
        "queries": [], "retrieval_calls": [], "selected_ids": [], "source_fragments": [],
        "source_manifest": [], "omitted_groups": [], "warnings": [], "generator_input": None,
        "generator_input_json": None,
    }

    def finish(state, error=None):
        report.update(state=state, error=error, elapsed_seconds=round(perf_counter() - started, 4))
        return report

    if any(b_report.get(key) != report[key] for key in ("request_id", "conversation_id", "source_message_id")):
        return finish("input_error", "Вход A и результат B относятся к разным запросам")
    if b_report.get("state") != "ok":
        return finish("upstream_error", "Блок B не завершён: " + str(b_report.get("error") or b_report.get("state")))
    analysis = b_report.get("analysis")
    if not isinstance(analysis, dict):
        return finish("input_error", "В отчёте B нет analysis")
    if analysis.get("status") == "needs_clarification":
        report["clarifying_question"] = analysis.get("clarifying_question")
        return finish("needs_clarification")
    query_list = analysis.get("search_queries")
    standalone = analysis.get("standalone_question")
    if (analysis.get("status") != "ready_for_retrieval" or not isinstance(query_list, list)
            or not 1 <= len(query_list) <= 6 or not isinstance(standalone, str) or not standalone.strip()
            or any(not isinstance(query, str) or not query.strip() for query in query_list)):
        return finish("input_error", "Нужен корректный разбор B со статусом ready_for_retrieval")
    if any(item.get("blocking") for item in analysis.get("missing_information", []) if isinstance(item, dict)):
        return finish("input_error", "ready_for_retrieval несовместим с блокирующим пробелом")
    # При сравнении у каждого договора уже есть отдельный запрос. Общий текст
    # нужен генератору, но не должен вытеснять целевые фрагменты из окна.
    routing = b_report.get("routing")
    comparison = isinstance(routing, dict) and routing.get("reason") == "contract_comparison"
    planned = query_list if comparison else [standalone, *query_list]
    report["queries"] = list(dict.fromkeys(query.strip() for query in planned))
    if comparison:
        refs = [entry["value"] for entry in analysis.get("facts", []) if isinstance(entry, dict)
                and entry.get("field") == "contract_number" and isinstance(entry.get("value"), str)]
        if len(set(refs)) < 2 or len(refs) != len(report["queries"]) or any(
                not query.startswith(f"Договор № {ref}. ") for ref, query in zip(refs, report["queries"])):
            return finish("input_error", "При сравнении нужен отдельный поисковый запрос по каждому договору")
    try:
        payload = {
            "question": prepared["current_message"]["content"], "resolved_question": standalone,
            "history": [{key: message[key] for key in ("id", "role", "content")} for message in prepared["history"]],
            "user_stated_facts": analysis.get("facts", []),
            "open_questions": list(analysis.get("missing_information", [])), "source_fragments": [],
        }
        fixed = settings.prompt_reserve + settings.answer_reserve + settings.framing_reserve
        report["budget"] = {"method": "utf8_byte_bound", "fixed_reserve": fixed,
                            "empty_payload_bound": payload_size(payload), "context_window": settings.context_window}
        if payload_size(payload) + fixed > settings.context_window:
            return finish("input_too_long", "Вопрос, история и резервы уже превышают окно; фрагменты не добавлялись")

        registry, ranked_lists, duplicates = {}, [], 0

        def register(raw):
            nonlocal duplicates
            chunk = canonical_chunk(raw)
            if chunk["id"] in registry:
                if registry[chunk["id"]] != chunk:
                    raise RetrievalError("Один ID обозначает разные тексты или метаданные: " + chunk["id"])
                duplicates += 1
            else:
                registry[chunk["id"]] = chunk
            return chunk["id"]

        for query_index, query in enumerate(report["queries"]):
            call_start = perf_counter()
            result = retriever.retrieve(query, top_k=settings.top_k)
            hits, support = unpack_result(result)
            if comparison and not hits:
                payload["open_questions"].append({
                    "item": f"Условия договора № {refs[query_index]}",
                    "reason": "По этому номеру нет фрагментов в выдаче. Условия другого договора их не подтверждают.",
                    "blocking": False,
                })
                report["warnings"].append("Пустая выдача по договору № " + refs[query_index])
            metadata = result.get("retrieval", {}) if isinstance(result, dict) else {}
            if isinstance(metadata, dict) and metadata.get("mode") == "contract_catalog":
                if hits or support or not isinstance(metadata.get("contract_lookup"), dict):
                    raise RetrievalError("Противоречивый результат проверки каталога.")
                if len(report["queries"]) == 1 and b_report.get("routing", {}).get("reason") in {
                        "explicit_contract", "confirmed_contract", "corrected_contract", "explicit_calculation_inputs"}:
                    payload["contract_lookup"] = metadata["contract_lookup"]
                    bound = payload_size(payload)
                    if bound + fixed > settings.context_window:
                        return finish("context_budget_exceeded", "Снимок каталога не помещается в окно.")
                    report["retrieval_calls"].append({
                        "query": query, "mode": "contract_catalog", "hit_ids": [], "context_count": 0,
                        "trace_file": metadata.get("trace_file"),
                        "elapsed_seconds": round(perf_counter() - call_start, 4)})
                    report["budget"].update(input_bound=bound, total_bound=bound + fixed,
                                            remaining=settings.context_window - bound - fixed)
                    report.update(retrieved_unique_count=0, duplicate_occurrences=0,
                                  generator_input=payload, generator_input_json=json.dumps(
                                      payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
                    return finish("ready")
            ranking = [register(raw) for raw in hits]
            for raw in support:
                register(raw)
            ranked_lists.append(deque(dict.fromkeys(ranking)))
            report["retrieval_calls"].append({"query": query, "hit_ids": ranking,
                                             "context_count": len(support),
                                             "elapsed_seconds": round(perf_counter() - call_start, 4)})
        report["retrieved_unique_count"] = len(registry)
        report["duplicate_occurrences"] = duplicates
        # Чередуем выдачи разных запросов; числовые score разных поисков не смешиваем.
        order, seen = [], set()
        while any(ranked_lists):
            for ranking in ranked_lists:
                if ranking:
                    identifier = ranking.popleft()
                    if identifier not in seen:
                        order.append(identifier)
                        seen.add(identifier)
        if not order:
            return finish("retrieval_empty", "В выдаче нет фрагментов. Это не означает, что ответа во всей базе нет")

        selected, selected_set = [], set()
        for identifier in order:
            if identifier in selected_set:
                continue
            group, visiting, missing = [], set(), []

            def include(required_id):
                if required_id in visiting:
                    return
                visiting.add(required_id)
                if required_id not in registry:
                    missing.append(required_id)
                    return
                group.append(required_id)
                for dependency in registry[required_id]["required_ids"]:
                    include(dependency)

            include(identifier)
            if missing:
                report["omitted_groups"].append({"hit_id": identifier, "reason": "missing_required_context", "missing_ids": missing})
                continue
            new_ids = [item for item in group if item not in selected_set]
            candidate = [*selected, *new_ids]
            proposed = dict(payload, source_fragments=[_generator_chunk(registry[item]) for item in candidate])
            bound = payload_size(proposed) + fixed
            if len(candidate) > settings.max_fragments or bound > settings.context_window:
                report["omitted_groups"].append({"hit_id": identifier, "reason": "context_budget",
                                                "group_ids": group, "proposed_bound": bound})
                continue
            selected = candidate
            selected_set.update(new_ids)
            payload = proposed
        if not selected:
            reason = ("incomplete_context" if all(group["reason"] == "missing_required_context"
                                                 for group in report["omitted_groups"]) else "context_budget_exceeded")
            return finish(reason, "Ни одна полная группа источников не подготовлена. См. omitted_groups")
        chunks = payload["source_fragments"]
        for chunk in chunks:
            if not chunk["metadata"].get("version_id"):
                report["warnings"].append("Неизвестна версия источника: " + chunk["id"])
        if report["omitted_groups"]:
            report["warnings"].append("Часть выдачи исключена; наличие всех необходимых оснований не установлено")
        report.update(source_fragments=chunks, selected_ids=selected, generator_input=payload,
                      generator_input_json=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                      source_manifest=[{"id": chunk["id"], "document": chunk["document"], "section": chunk["section"],
                                        "version_id": chunk["metadata"].get("version_id"),
                                        "text_sha256": hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()}
                                       for chunk in chunks])
        report["budget"].update(input_bound=payload_size(payload), total_bound=payload_size(payload) + fixed,
                                remaining=settings.context_window - payload_size(payload) - fixed)
        return finish("ready")
    except (RetrievalError, OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        # Не продолжаем с частичной выдачей, если один поисковый вызов сломался.
        return finish("retrieval_error", str(error))


def display_context(report, *, as_json=False):
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print("\nБлок C:", report["state"])
    print("Источник фрагментов:", report["backend"].get("mode"))
    if report["state"] == "needs_clarification":
        print("Уточнение:", report.get("clarifying_question"))
    elif report["state"] != "ready":
        print(report["error"])
    else:
        print("Вопрос:", report["generator_input"]["question"])
        print("Подготовлено фрагментов:", len(report["source_fragments"]))
        for chunk in report["source_fragments"]:
            print(f"\n[{chunk['id']}] {chunk['document']} — {chunk['section']}")
            print(chunk["text"])
        print("\nБюджет:", report["budget"]["total_bound"], "/", report["budget"]["context_window"])
    for warning in report["warnings"]:
        print("Примечание:", warning)
