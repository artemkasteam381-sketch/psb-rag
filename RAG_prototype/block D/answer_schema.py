"""Схема черновика D и предварительные проверки формата/цитат без зависимостей."""

import json


SCHEMA_VERSION = "block-d-v1"


class AnswerValidationError(ValueError):
    pass


def text_schema(maximum):
    return {"type": "string", "minLength": 1, "maxLength": maximum}


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array_schema(items, maximum, minimum=0):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}


ANSWER_SCHEMA = object_schema({
    "status": {"type": "string", "enum": ["answered", "partial", "insufficient_context", "needs_clarification"]},
    "claims": array_schema(object_schema({
        "text": text_schema(2000),
        "citations": array_schema(object_schema({"chunk_id": text_schema(300), "quote": text_schema(2500)}), 6, 1),
    }), 12),
    "missing_information": array_schema(text_schema(1000), 8),
    "clarifying_question": {"type": ["string", "null"], "minLength": 1, "maxLength": 1200},
})


def require(condition, message):
    if not condition:
        raise AnswerValidationError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "JSON содержит повторяющийся ключ")
        result[key] = value
    return result


def _reject_constant(value):
    raise AnswerValidationError("В JSON недопустимы NaN и Infinity")


def strict_json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as error:
        raise AnswerValidationError("Нужен корректный JSON без Markdown и дополнительного текста") from error


def _shape(value, schema, path="answer"):
    actual = ("null" if value is None else "boolean" if type(value) is bool else
              "object" if type(value) is dict else "array" if type(value) is list else
              "string" if type(value) is str else "unsupported")
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    require(actual in types, path + ": неверный тип")
    if "enum" in schema:
        require(value in schema["enum"], path + ": неизвестный статус")
    if actual == "object":
        require(set(value) == set(schema["required"]), path + ": неверный набор полей")
        for name, child in schema["properties"].items():
            _shape(value[name], child, path + "." + name)
    elif actual == "array":
        require(schema["minItems"] <= len(value) <= schema["maxItems"], path + ": неверное число элементов")
        for index, child in enumerate(value):
            _shape(child, schema["items"], f"{path}[{index}]")
    elif actual == "string":
        require(bool(value.strip()) and schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 100000),
                path + ": пустая или слишком длинная строка")


def validate_draft(raw, chunks):
    """Возвращает dict. Проверяет наличие цитаты, но не поддержку смысла вывода."""
    answer = strict_json(raw)
    _shape(answer, ANSWER_SCHEMA)
    by_id = {}
    for chunk in chunks:
        require(isinstance(chunk, dict) and isinstance(chunk.get("id"), str)
                and isinstance(chunk.get("text"), str), "Некорректный список источников")
        require(chunk["id"] not in by_id, "Повтор ID источника")
        by_id[chunk["id"]] = chunk["text"]
    status = answer["status"]
    if status in {"answered", "partial"}:
        require(bool(answer["claims"]), "answered/partial требует хотя бы один вывод")
    else:
        require(not answer["claims"], "При недостатке контекста/уточнении claims должен быть пустым")
    if status == "answered":
        require(not answer["missing_information"], "answered требует пустой missing_information")
    else:
        require(bool(answer["missing_information"]), "Укажи существенные недостающие сведения")
    if status == "needs_clarification":
        require(isinstance(answer["clarifying_question"], str), "Нужен конкретный уточняющий вопрос")
    else:
        require(answer["clarifying_question"] is None, "clarifying_question должен быть null")
    for i, claim in enumerate(answer["claims"]):
        for j, citation in enumerate(claim["citations"]):
            require(citation["chunk_id"] in by_id, f"claims[{i}].citations[{j}]: неизвестный ID")
            require(citation["quote"] in by_id[citation["chunk_id"]],
                    f"claims[{i}].citations[{j}]: цитата отсутствует в тексте источника")
    return answer
