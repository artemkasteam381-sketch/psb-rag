"""Схема разбора вопроса и проверки происхождения извлечённых сведений.

Используется небольшой набор правил JSON Schema, заданный ниже; это не
универсальная реализация стандарта. Дополнительные пакеты не требуются.
"""

import json


SCHEMA_VERSION = "block-b-v1"


class AnalysisValidationError(ValueError):
    pass


def text_schema(max_length=1500):
    return {"type": "string", "minLength": 1, "maxLength": max_length}


def object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def array_schema(items, maximum, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


ANALYSIS_SCHEMA = object_schema({
    "status": {"type": "string", "enum": ["ready_for_retrieval", "needs_clarification"]},
    "relation_to_history": {"type": "string", "enum": ["new_task", "continuation", "unclear"]},
    "standalone_question": text_schema(2500),
    "subquestions": array_schema(text_schema(), 8, 1),
    "search_queries": array_schema(text_schema(1000), 6),
    "facts": array_schema(object_schema({
        "field": text_schema(80),
        "value": text_schema(600),
        "source_kind": {"type": "string", "enum": ["user_text", "user_form"]},
        "source_message_id": text_schema(100),
        "quote": text_schema(1500),
    }), 16),
    "missing_information": array_schema(object_schema({
        "item": text_schema(300),
        "reason": text_schema(600),
        "blocking": {"type": "boolean"},
    }), 8),
    "clarifying_question": {"type": ["string", "null"], "minLength": 1, "maxLength": 1000},
})


def _require(condition, message):
    if not condition:
        raise AnalysisValidationError(message)


def _validate_shape(value, schema, path="result"):
    types = schema["type"]
    types = types if isinstance(types, list) else [types]
    actual = ("null" if value is None else "boolean" if type(value) is bool else
              "object" if type(value) is dict else "array" if type(value) is list else
              "string" if type(value) is str else "unsupported")
    _require(actual in types, f"{path}: неверный тип, ожидается {types}")
    if "enum" in schema:
        _require(value in schema["enum"], f"{path}: значение вне допустимого списка")
    if actual == "object":
        _require(set(value) == set(schema["required"]), f"{path}: неверный набор полей")
        for key, child in schema["properties"].items():
            _validate_shape(value[key], child, path + "." + key)
    elif actual == "array":
        _require(schema["minItems"] <= len(value) <= schema["maxItems"],
                 f"{path}: неверное число элементов")
        for index, child in enumerate(value):
            _validate_shape(child, schema["items"], f"{path}[{index}]")
    elif actual == "string":
        _require(bool(value.strip()), f"{path}: пустая строка")
        _require(schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 100000),
                 f"{path}: неверная длина строки")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "JSON содержит повторяющийся ключ")
        result[key] = value
    return result


def _reject_constant(value):
    raise AnalysisValidationError("JSON содержит недопустимую числовую константу")


def validate_analysis(raw, prepared):
    """Проверяет JSON, статусы и дословные выдержки из пользовательского ввода.

    Не доказывает правильность смыслового разбора и не проверяет документы:
    документы на вход этого блока ещё не подаются.
    """
    try:
        result = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, TypeError) as error:
        raise AnalysisValidationError("Ответ модели не является корректным JSON") from error
    _validate_shape(result, ANALYSIS_SCHEMA)
    messages = [*prepared["history"], prepared["current_message"]]
    user_sources = {message["id"]: message["content"] for message in messages
                    if message["role"] == "user"}
    forms = prepared.get("explicit_context", {})
    for index, fact in enumerate(result["facts"]):
        if fact["source_kind"] == "user_text":
            source = user_sources.get(fact["source_message_id"])
        else:
            legacy = forms.get(fact["field"])
            source = (legacy.get("raw") if isinstance(legacy, dict)
                      and legacy.get("source_kind") == "user_form"
                      and legacy.get("source_message_id") == fact["source_message_id"]
                      and fact["source_message_id"] in user_sources else None)
        _require(isinstance(source, str), f"facts[{index}]: неизвестный пользовательский источник")
        _require(fact["quote"] in source, f"facts[{index}]: цитата отсутствует в исходном вводе")
        _require(fact["value"] in fact["quote"], f"facts[{index}]: значение отсутствует в цитате")
    blocking = any(item["blocking"] for item in result["missing_information"])
    if result["status"] == "ready_for_retrieval":
        _require(not blocking, "ready_for_retrieval несовместим с blocking=true")
        _require(result["clarifying_question"] is None, "Готовый запрос не должен содержать уточняющий вопрос")
        _require(bool(result["search_queries"]), "Для поиска нужен хотя бы один search_queries")
    else:
        _require(blocking, "Модель запросила уточнение (needs_clarification), но не указала, "
                 "что мешает начать поиск. В missing_information нет записи с blocking=true.")
        _require(isinstance(result["clarifying_question"], str), "Нужен конкретный уточняющий вопрос")
    # Статус назначает код, а не модель. Сведения не подтверждены документами.
    for fact in result["facts"]:
        fact["status"] = "user_stated"
    return result
