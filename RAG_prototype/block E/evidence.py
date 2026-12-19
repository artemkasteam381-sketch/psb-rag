"""Связь черновика с фактическим вводом D и локальные проверки доказательств."""

from decimal import Decimal
from fractions import Fraction
import hashlib
import re

from answer_generator import compact, validate_context
from answer_schema import SCHEMA_VERSION, strict_json, validate_draft
from penalty import read_terms, render_calculation


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generator_settings(report):
    settings = report.get("settings")
    if not isinstance(settings, dict) or not isinstance(settings.get("model"), str) or not settings["model"].strip():
        raise ValueError("В готовом отчёте D отсутствует модель генератора.")
    window, reserve = settings.get("num_ctx"), settings.get("num_predict")
    if (type(window) is not int or type(reserve) is not int or window < 2048 or not 128 <= reserve < window - 512
            or settings.get("think") not in ("off", "on", "default")):
        raise ValueError("В отчёте D некорректные параметры генерации.")
    return settings


def checked_input(report, original_c=None):
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Ожидается полный отчёт block-d-v1.")
    for key in ("request_id", "conversation_id", "source_message_id", "created_at"):
        if not isinstance(report.get(key), str) or not report[key].strip():
            raise ValueError("В отчёте D отсутствует " + key)
    generator_settings(report)
    for key in ("prompt_sha256", "schema_sha256"):
        if not isinstance(report.get(key), str) or not re.fullmatch("[a-f0-9]{64}", report[key]):
            raise ValueError("В отчёте D некорректный " + key)
    attempts = report.get("attempts")
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= 2:
        raise ValueError("Некорректный счётчик попыток D.")
    for n, attempt in enumerate(attempts, 1):
        if not isinstance(attempt, dict) or type(attempt.get("number")) is not int or attempt["number"] != n:
            raise ValueError("Нарушена последовательность попыток D.")
    raw = attempts[-1].get("raw_response")
    if not isinstance(raw, str) or strict_json(raw) != report.get("draft"):
        raise ValueError("Поле draft расходится с последним исходным ответом D.")

    payload = report.get("input")
    snapshot = {"generator_input": payload, "generator_input_json": compact(payload),
                "source_fragments": report.get("source_fragments"), "source_manifest": report.get("source_manifest")}
    if original_c is not None:
        if not isinstance(original_c, dict) or original_c.get("state") != "ready":
            raise ValueError("Для --context-file нужен готовый отчёт C.")
        for key in ("request_id", "conversation_id", "source_message_id"):
            if original_c.get(key) != report[key]:
                raise ValueError("Отчёты C и D относятся к разным сообщениям.")
        for key in ("generator_input", "source_fragments", "source_manifest"):
            if original_c.get(key) != snapshot[key]:
                raise ValueError("Вход D расходится с сохранённым C.")
        snapshot = original_c
    payload, wire = validate_context(snapshot)
    if digest(wire) != report.get("context_sha256"):
        raise ValueError("Хеш входа D расходится с JSON. Для нестандартной сериализации передай исходный C через --context-file.")
    for chunk, entry in zip(payload["source_fragments"], snapshot["source_manifest"]):
        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, dict) or any(entry.get(k) != chunk[k] for k in ("document", "section")):
            raise ValueError("Реквизиты источника расходятся с манифестом.")
        if entry.get("version_id") != metadata.get("version_id"):
            raise ValueError("Редакция источника расходится с манифестом.")
    return payload, raw


def formal_check(raw, chunks, use_guardrails=False):
    # Правила схемы, статусов и дословных цитат общие с установленным D.
    if use_guardrails:
        from guard_backend import check_with_guard
        check_with_guard(raw, chunks)
    return validate_draft(raw, chunks)


def check_calculation(question, chunks, answer):
    """Повторно читаем условие и сверяем весь ответ, включая статус и цитату.

    В D вычисляют две суммы в рублях. Здесь сначала ограничиваем накопленную
    ставку, а затем рассчитываем точное число копеек рациональной арифметикой.
    """
    t = read_terms(question, chunks)
    if t is None:
        raise ValueError("Нет однозначного условия для проверки расчёта по пункту.")
    percent = Fraction(t.rate) * t.days
    cap = Fraction(t.cap)
    kopecks = [Fraction(t.amount) * p for p in (percent, cap, min(percent, cap))]
    if any(k.denominator != 1 for k in kopecks):
        raise ValueError("Точный результат требует уточнить правила округления.")
    expected = render_calculation(t, *(Decimal(k.numerator).scaleb(-2) for k in kopecks))
    if expected != answer:
        raise ValueError("Расчёт, текст ответа, цитата или статус не совпали с проверкой по пункту.")
    return {
        "claim_checks": [{"index": 1, "verdict": "supported", "evidence": expected["claims"][0]["citations"],
                          "reason": "Договор, пункт, просрочка оплаты, дневная ставка и предел совпали. "
                                    "Начисление и итог проверены отдельно в копейках."}],
        "coverage": {"verdict": "pass", "evidence": [],
                     "reason": "Вопрос содержит один расчёт. Указаны начисление, предел и итог."},
        "status": {"verdict": "pass", "evidence": [],
                   "reason": "Одна сумма долга, один срок и один подходящий пункт в источниках."},
    }


# Два узких сравнения только для непосредственно сформулированных условий аренды.
# Проверяем значения с одинаковыми единицами и периодом. Остальное оценивает рецензент.
MONTHLY_RENT = re.compile(
    r"\bарендная\s+плата\s*(?:(?:составляет|равна)\s+|[—–:-]\s*)?"
    r"(?P<value>\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[,.](?P<fraction>\d{1,2}))?"
    r"(?:\s*\([^()\n\d]*\))?\s*(?:рублей|рубля|рубль|руб\.?|₽)\s+в\s+месяц\b", re.I)
DUE_DAY = re.compile(
    r"\bне\s+позднее\s+(?P<value>[1-9]|[12]\d|3[01])(?:[-‐‑–]?(?:го|ого))?"
    r"\s+числа\s+текущего\s+месяца\b", re.I)
CONDITIONAL = re.compile(r"\b(?:если|при\s+условии|после|до\s+изменения|без\s+ндс|например|расч[её]т\w*|за\s+два|итого)\b|[×=*]", re.I)


def comparable_values(pattern, text):
    values = set()
    for match in pattern.finditer(text):
        whole = "".join(match["value"].split())
        fraction = match.groupdict().get("fraction") or "0"
        values.add(Decimal(whole + "." + fraction))
    return values


def format_number(value):
    text = f"{value:,.0f}" if value == value.to_integral_value() else f"{value:,f}".rstrip("0")
    return text.replace(",", " ").replace(".", ",")


def number_issues(answer):
    issues = []
    for index, claim in enumerate(answer["claims"], 1):
        text = claim["text"]
        quotes = [c["quote"] for c in claim["citations"]]
        if CONDITIONAL.search(text) or any(CONDITIONAL.search(q) for q in quotes):
            continue
        for label, pattern in (("арендная плата за месяц в рублях", MONTHLY_RENT),
                               ("крайний день текущего месяца", DUE_DAY)):
            actual = comparable_values(pattern, text)
            cited = set().union(*(comparable_values(pattern, q) for q in quotes))
            if len(actual) == len(cited) == 1 and actual != cited:
                value, expected = next(iter(actual)), next(iter(cited))
                issues.append(f"Вывод {index}, {label}. В черновике {format_number(value)}, в цитате {format_number(expected)}.")
    return issues
