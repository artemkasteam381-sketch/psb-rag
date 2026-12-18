"""Проверяем номер по снимку всего каталога. Ранг фрагмента не доказывает отсутствие договора."""

import hashlib
import json
import re


METHOD = "contract_catalog"
NUMBER = re.compile(r"(?<!\w)[а-яёa-z]{1,12}\s*[-‐‑‒–—−]\s*\d{1,8}\s*/\s*\d{4}(?![\w/‐‑–—-])", re.I)
_HEX = re.compile(r"[a-f0-9]{64}")


def normalize(number):
    # Пробелы, дефисы и регистр. Сохраняем префикс, ведущие нули и полный год.
    return re.sub("[‐‑‒–—−]", "-", "".join(number.upper().split()))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _fingerprint(number):
    # Латинская A часто попадает в русский номер при смене раскладки.
    # Совпадение запрещает автоматический отказ, само по себе не доказывает тождество.
    return _digest(normalize(number).replace("A", "А"))


def build_index(documents, documents_sha256):
    """Распознанные номера из заголовков и текстов всех документов, включая приложения."""
    rows = []
    for doc in documents:
        if doc.get("parse_status") != "parsed":
            return None
        title = doc["metadata"].get("title")
        pieces = [title, *(node.get("own_text") for node in doc["nodes"])]
        if not all(isinstance(x, str) for x in pieces):
            return None
        numbers = {_fingerprint(n) for part in pieces for n in NUMBER.findall(part)}
        if doc["metadata"].get("source_type") == "contract" and not NUMBER.search(title):
            # Ненадёжная разметка. Не подменяем отсутствие индекса отсутствием договора.
            return None
        rows.append(sorted(numbers))
    if not rows or not any(rows):
        return None
    return dict(documents_sha256=documents_sha256, documents=len(rows), rows=rows,
                index_sha256=_digest([documents_sha256, rows]))


def target_number(question):
    numbers = {normalize(n) for n in NUMBER.findall(question)}
    if len(numbers) != 1:
        return None
    number = numbers.pop()
    # Другой документ, сопоставление с законом или составной запрос требуют обычной выдачи.
    if re.search(r"\b(?:ст\.|стать[ияею]|[а-я]+-фз|кодекс\w*|закон\w*|регламент\w*|записк\w*|"
                 r"письм\w*|приказ\w*|накладн\w*|сч[её]т\w*|инструкци\w*|сравни\w*|сопостав\w*)"
                 r"(?!\w)", question, re.I):
        return None
    if not re.search(r"\b(?:договор\w*|контракт\w*|аренд\w*|штраф\w*|неустойк\w*|оплат\w*|"
                     r"поставк\w*|расторж\w*|пен(?:и|ей|я|ю)|пункт\w*)\b", question, re.I):
        return None
    return number


def missing_number(question, index):
    number = target_number(question)
    if not number or not index:
        return None
    target = _fingerprint(number)
    if any(target in row for row in index["rows"]):
        return None
    return number


def scoped_documents(question, index, documents):
    """Сохраняем сам договор и упоминающие его приложения, без других договоров."""
    number = target_number(question)
    if not number or not index:
        return None
    key = _fingerprint(number)
    matching, related = set(), set()
    for doc, row in zip(documents, index["rows"]):
        meta = doc["metadata"]
        if meta["source_type"] == "contract":
            if any(_fingerprint(n) == key for n in NUMBER.findall(meta["title"])):
                matching.add(meta["document_id"])
        elif key in row:
            related.add(meta["document_id"])
    return matching | related if matching else None


def validate_absence(payload):
    """Отказ допустим только для одного номера, названного пользователем."""
    lookup = payload.get("contract_lookup")
    if not isinstance(lookup, dict) or payload.get("source_fragments") != []:
        raise ValueError("Отсутствует отдельный результат проверки каталога.")
    index = lookup.get("index")
    if not isinstance(index, dict):
        raise ValueError("Нет снимка каталога.")
    digest = index.get("documents_sha256")
    rows = index.get("rows")
    if not (isinstance(digest, str) and _HEX.fullmatch(digest)
            and isinstance(rows, list) and rows and any(rows)
            and type(index.get("documents")) is int and index["documents"] == len(rows)
            and all(isinstance(r, list) and all(isinstance(v, str) and _HEX.fullmatch(v) for v in r)
                    for r in rows)
            and index.get("index_sha256") == _digest([digest, rows])):
        raise ValueError("Неполный или повреждённый индекс договоров.")
    question = payload.get("resolved_question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Нет поискового вопроса для проверки договора.")
    number = missing_number(question, index)
    if not number or lookup.get("number") != number:
        raise ValueError("Каталог не подтверждает отсутствие номера.")
    users = [m["content"] for m in payload.get("history", [])
             if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
    current = payload["question"]
    if current != question and not users:
        raise ValueError("Уточнение без исходного сообщения.")
    # Номер должен встречаться в последней реплике пользователя с номером.
    mentioned = next(({normalize(n) for n in NUMBER.findall(text)} for text in reversed([*users, current])
                      if NUMBER.search(text)), set())
    if mentioned != {number}:
        raise ValueError("Номер не подтверждён сообщением пользователя.")
    return number


def absence_answer(payload):
    number = validate_absence(payload)
    question = payload["resolved_question"]
    if re.search(r"\bштраф\w*", question, re.I):
        detail = ("Размер штрафа за досрочное расторжение" if
                  re.search(r"досрочн\w*\s+расторжен\w*", question, re.I) else "Размер штрафа")
    else:
        detail = "Запрошенные условия"
    if question != payload["question"].strip() and not NUMBER.search(payload["question"]):
        message = (f"Номер {number} уже указан. В доступной базе договор с этим номером не найден. "
                   f"{detail} подтвердить нельзя. Для ответа понадобится текст договора.")
    else:
        message = (f"В доступной базе договор № {number} не найден. {detail} по этому договору "
                   "подтвердить нельзя. Проверьте номер или добавьте текст договора в базу.")
    return dict(status="insufficient_context", claims=[], missing_information=[message],
                clarifying_question=None)


def check_absence(payload, candidate):
    if candidate != absence_answer(payload):
        raise ValueError("Ответ отличается от проверенного результата поиска по номеру.")
    return {"claim_checks": [],
            "coverage": {"verdict": "pass", "reason": "Проверены все записи каталога по номеру пользователя.",
                         "evidence": []},
            "status": {"verdict": "pass", "reason": "Документ не найден в этой базе. Условия не приписаны.",
                       "evidence": []}}
