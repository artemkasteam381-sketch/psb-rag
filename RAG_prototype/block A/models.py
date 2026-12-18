"""Данные блока A и осторожное приведение явно введённых дат к формату."""

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import re


FIELD_LABELS = {
    "contract_number": "Номер договора",
    "counterparty": "Контрагент",
    "event_date": "Дата события",
}


class ContextConflict(ValueError):
    """Замена контекста требует явного решения: исправление или новая задача."""


@dataclass(frozen=True)
class FactValue:
    raw: str
    value: str | None
    precision: str | None = None
    needs_clarification: bool = False

    def to_dict(self):
        return asdict(self)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


MONTHS = {
    word: number
    for number, forms in enumerate([
        "январь января январе", "февраль февраля феврале", "март марта марте",
        "апрель апреля апреле", "май мая мае", "июнь июня июне",
        "июль июля июле", "август августа августе", "сентябрь сентября сентябре",
        "октябрь октября октябре", "ноябрь ноября ноябре", "декабрь декабря декабре",
    ], 1)
    for word in forms.split()
}


def normalize_event_date(raw):
    """Сохраняет точность day/month/year. Не угадывает относительные даты."""
    clean = raw.strip().lower()
    clean = re.sub(r"^в\s+", "", clean)
    clean = re.sub(r"\s*(?:г\.|года|г)$", "", clean).strip()
    year = month = day = None
    precision = None
    if match := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", clean):
        year, month, day = map(int, match.groups())
        precision = "day"
    elif match := re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", clean):
        day, month, year = map(int, match.groups())
        precision = "day"
    elif match := re.fullmatch(r"(\d{4})-(\d{2})", clean):
        year, month = map(int, match.groups())
        precision = "month"
    elif re.fullmatch(r"\d{4}", clean):
        year, precision = int(clean), "year"
    elif match := re.fullmatch(r"(?:(\d{1,2})\s+)?([а-яё]+)\s+(\d{4})", clean):
        day_text, month_text, year_text = match.groups()
        if month_text in MONTHS:
            year, month = int(year_text), MONTHS[month_text]
            day = int(day_text) if day_text else None
            precision = "day" if day is not None else "month"
    if precision is not None:
        try:
            date(year, month if month is not None else 1, day if day is not None else 1)
        except ValueError:
            pass
        else:
            value = f"{year:04d}"
            if month is not None:
                value += f"-{month:02d}"
            if day is not None:
                value += f"-{day:02d}"
            return FactValue(raw=raw, value=value, precision=precision)
    return FactValue(raw=raw, value=None, precision="unknown", needs_clarification=True)


def normalize_explicit_fields(fields):
    """Отсутствующий ключ — сохранить прежнее; None — явно очистить поле."""
    if fields is None:
        return {}
    if not isinstance(fields, dict):
        raise ValueError("explicit_fields должен быть словарём.")
    unknown = set(fields) - set(FIELD_LABELS)
    if unknown:
        raise ValueError(f"Неизвестные поля: {sorted(unknown)}")
    result = {}
    for field, raw in fields.items():
        if raw is None:
            result[field] = None
        elif not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Поле {field} должно содержать текст либо None для очистки.")
        elif field == "event_date":
            result[field] = normalize_event_date(raw).to_dict()
        else:
            # Не превращаем «Альфа» в «Альфа-Трейд» и не заменяем буквы/кавычки.
            result[field] = FactValue(raw=raw, value=raw.strip()).to_dict()
    return result
