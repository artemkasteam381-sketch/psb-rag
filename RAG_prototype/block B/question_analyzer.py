"""Блок B. Выделяем однозначный объект поиска до запроса уточнений у модели."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

from analysis_schema import ANALYSIS_SCHEMA, SCHEMA_VERSION, AnalysisValidationError, validate_analysis
from ollama_client import GenerationTruncated, OllamaClient, OllamaError, Settings


PROMPT_PATH = Path(__file__).with_name("system_prompt.txt")

# Идентификаторы договоров этого корпуса, включая дефис и неразрывный дефис.
_CONTRACT = re.compile(r"(?<!\w)[а-яёa-z]{1,12}\s*[-‐‑‒–—−]\s*\d{1,8}\s*/\s*\d{4}(?![\w/‐‑–—-])", re.I)
_CONFIRM = re.compile(r"\s*(?:да[, ]+)?(?:подтверждаю(?: номер)?|номер (?:верный|верен)|"
                      r"вс[её] верно|верно|именно так|да)[.! ]*\s*", re.I)
_NUMBER_PROMPT = re.compile(r"\b(?:подтверд\w*|проверь\w*|уточни\w*|верно ли|не найден\w*)\b", re.I)
_REPLACEMENT = re.compile(r"\s*(?:(?:нет|да|поправка|исправление|ошибся|подтверждаю)[,.: ]+)?"
                          r"(?:(?:правильный |верный |точный )?номер(?: договора)?|"
                          r"имел[аи]? в виду|имею в виду|договор)?[\s:№]*"
                          + _CONTRACT.pattern + r"[.!\s]*", re.I)
_CALC_FIELDS = {
    "contract_number": _CONTRACT,
    "clause": re.compile(r"\b(?:п\.|пункт(?:а|у|е|ом)?)\s*(\d+(?:\.\d+)+)(?!\w|\.\d)", re.I),
    "amount": re.compile(r"(?<![\w.,−-])(?:\d{1,3}(?:[ \xa0\u202f]\d{3})+|\d+)(?:[.,]\d{1,2})?"
                         r"\s*(?:руб(?:ль|ля|лей)?\b|₽)", re.I),
    "delay": re.compile(r"(?<![\w.,−-])\d+\s*(?:дней|дня|день|дн\b\.?|суток|сутки)(?!\w)", re.I),
}
_PENALTY = re.compile(r"\b(?:неустойк\w*|пен(?:и|ей|я|ю|ям|ях))\b", re.I)
_RULE_REQUEST = re.compile(
    r"\b(?:формул(?:а|у|ы|е|ой|ами|ах)?\b|"
    r"(?:текст\w*|выдержк\w*|скан\w*|копи[яюи]\w*)\s+(?:из\s+)?(?:самого\s+)?"
    r"(?:договор\w*|соглашени\w*|пункт\w*|п\.|раздел\w*|регламент\w*)|"
    r"содержани\w*\s+(?:пункт\w*|п\.|договор\w*)|"
    r"(?:порядок|условия|правил\w*)\s+(?:расч[её]та|начисления)|"
    r"(?:ставк\w*|процент\w*)\s+(?:неустойк\w*|пен[еиьяй]\w*))", re.I)


def direct_calculation(prepared):
    """Для поиска достаточно одной явной ссылки и параметров текущего сообщения.

    Реквизиты ещё не доказывают наличие документа. Условия и применимость
    формулы можно установить только по результату поиска.
    """
    msg = prepared["current_message"]
    question = msg["content"]
    if len(question) > 1000 or not _PENALTY.search(question):
        return None
    facts = []
    for field, pattern in _CALC_FIELDS.items():
        matches = list(pattern.finditer(question))
        if len(matches) != 1:
            return None
        match = matches[0]
        value = match.group(1) if field == "clause" else match.group()
        if len(value) > 600 or len(msg["id"]) > 100:
            return None
        facts.append(dict(field=field, value=value, quote=match.group(), source_kind="user_text",
                          source_message_id=msg["id"]))
    data = dict(status="ready_for_retrieval", relation_to_history="new_task",
                standalone_question=question, subquestions=[question], search_queries=[question],
                facts=facts, missing_information=[], clarifying_question=None)
    return validate_analysis(json.dumps(data, ensure_ascii=False), prepared)


def _number_key(text):
    return re.sub(r"\s+|[-‐‑‒–—−]", "", text).casefold()


def _unique_number(text):
    matches = {_number_key(n): n for n in _CONTRACT.findall(text)}
    return next(iter(matches.values())) if len(matches) == 1 else None


_COMPARE = re.compile(r"\b(?:сравни(?:те|ть)?|сопостав(?:ь|ьте|ить)|чем отличаются|"
                      r"в ч[её]м (?:разница|различия|отличие|отличия))\b", re.I)
_OTHER_SOURCE = re.compile(r"\b(?:ст\.|стать[ияею]|кодекс\w*|закон\w*|регламент\w*|"
                           r"записк\w*|письм\w*|приказ\w*|накладн\w*|сч[её]т\w*|инструкци\w*)(?!\w)", re.I)


def comparison_request(prepared):
    """При явном сравнении нужны все перечисленные договоры. Не выбираем один из них."""
    msg = prepared["current_message"]
    q = msg["content"].strip()
    if (len(q) > 1000 or len(msg["id"]) > 100 or not _COMPARE.search(q)
            or _OTHER_SOURCE.search(q) or re.search(
                r"\b(?:или|либо|не\s+сравни\w*|не\s+сопостав\w*|фз|(?:гк|тк|нк|апк|гпк)\s+рф)\b", q, re.I)):
        return None
    numbers = {}
    for n in _CONTRACT.findall(q):
        numbers.setdefault(_number_key(n), n)
    if not 2 <= len(numbers) <= ANALYSIS_SCHEMA["properties"]["search_queries"]["maxItems"]:
        return None

    # Для ранжирования оставляем общий предмет сравнения, без подмешивания имени
    # второго поставщика. Вопрос и связь сторон с договорами передаём D без изменений.
    topic = _COMPARE.sub(" ", q)
    topic = re.sub(r'\bпожалуйста\b', ' ', topic, flags=re.I)
    topic = re.sub(r'(?:(?:\bу\s+)?(?:«[^»\n]+»|"[^"\n]+")|\bу\s+[\w‐‑–—-]+(?=\s+по\b))'
                   r'\s*(?=(?:по\s+)?(?:договор\w*\s*)?№?\s*'
                   + _CONTRACT.pattern + ')', ' ', topic, flags=re.I)
    topic = re.sub(r"(?:\bпо\s+)?(?:\bдоговор\w*\s*)?№?\s*" + _CONTRACT.pattern, " ", topic, flags=re.I)
    topic = re.sub(r"\b(?:и|между)\s*(?=[.?!,;]|$)", " ", topic, flags=re.I)
    topic = re.sub(r"\s+([.?!,])", r"\1", " ".join(topic.split())).strip(" .,?!:;")
    if not re.search(r"[а-яёa-z]{3,}", re.sub(
            r"\b(?:эти|этих|этими|двух|двум|для|мне|между|них|это|тем|также|тоже|теперь|снова)\b", " ", topic, flags=re.I), re.I):
        return None
    # Лексический поиск не объединяет существительное «оплата» и глагол «оплачивать».
    if re.search(r"\bоплат\w*", topic, re.I):
        topic += ". Оплачивать, порядок расчётов"
    queries = [f"Договор № {n}. {topic}" for n in numbers.values()]
    if any(len(qry) > 1000 for qry in queries) or any(len(n) > 600 for n in numbers.values()):
        return None
    facts = [dict(field="contract_number", value=n, quote=n, source_kind="user_text",
                  source_message_id=msg["id"]) for n in numbers.values()]
    data = dict(status="ready_for_retrieval", relation_to_history="new_task", standalone_question=q,
                subquestions=[q], search_queries=queries, facts=facts,
                missing_information=[], clarifying_question=None)
    return validate_analysis(json.dumps(data, ensure_ascii=False), prepared), "contract_comparison"


def _previous_request(history):
    """Берём номер только из реплики пользователя в текущей цепочке уточнений."""
    pos = len(history)
    source, active, expected = None, None, set()
    while pos >= 2:
        user, reply = history[pos-2:pos]
        if user["role"] != "user" or reply["role"] != "assistant":
            return None
        prompt = reply["content"]
        if not _NUMBER_PROMPT.search(prompt) or not re.search(
                r"\b(?:номер\w*|наличи\w*|не найден\w*)\b", prompt, re.I):
            return None
        expected.update(_number_key(n) for n in _CONTRACT.findall(prompt))
        pos -= 2
        if _CONFIRM.fullmatch(user["content"]):
            continue
        number = _unique_number(user["content"])
        if not number or expected - {_number_key(number)}:
            return None
        if source is None:
            source, active = user, number
        if _REPLACEMENT.fullmatch(user["content"]):
            expected.clear()
            continue
        return user["content"], source, active
    return None


def contract_request(prepared):
    """Одно явно названное соглашение можно искать, даже если его нет в каталоге."""
    msg = prepared["current_message"]
    query = msg["content"].strip()
    number = _unique_number(query)
    relation, reason = "new_task", "explicit_contract"
    if _CONFIRM.fullmatch(query) or _REPLACEMENT.fullmatch(query):
        previous = _previous_request(prepared["history"])
        if previous is None:
            return None
        original, user, old = previous
        relation = "continuation"
        if number:
            reason = "confirmed_contract" if _number_key(number) == _number_key(old) else "corrected_contract"
        else:
            msg, number = user, old
            reason = "confirmed_contract"
        query = _CONTRACT.sub(lambda _: number, original).strip()
    if (not number or len(query) > 1000 or len(number) > 600 or len(msg["id"]) > 100
            or not re.search(r"[а-яёa-z]{2,}", _CONTRACT.sub("", query), re.I)):
        return None
    # Короткий ответ на другой вопрос («А по ...?») требует разбора истории.
    if relation == "new_task" and prepared["history"] and re.match(
            r"^(?:а (?:по|если|для)|тогда|вместо|имел[аи]? в виду|имею в виду|нет[, ]|поправка)\b", query, re.I):
        return None
    if _OTHER_SOURCE.search(query) or re.search(r"\b(?:сравни\w*|сопостав\w*)", query, re.I):
        return None
    fact = dict(field="contract_number", value=number, quote=number,
                source_kind="user_text", source_message_id=msg["id"])
    data = dict(status="ready_for_retrieval", relation_to_history=relation,
                standalone_question=query, subquestions=[query], search_queries=[query],
                facts=[fact], missing_information=[], clarifying_question=None)
    return validate_analysis(json.dumps(data, ensure_ascii=False), prepared), reason


_PERIOD = re.compile(
    r"\b(?:(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.\d{4}|"
    r"(?:\d{1,2}\s+)?(?:январ[яе]|феврал[яе]|март[ае]|апрел[яе]|ма[яе]|июн[яе]|июл[яе]|"
    r"август[ае]|сентябр[яе]|октябр[яе]|ноябр[яе]|декабр[яе])\s+\d{4})\b", re.I)
_APPROVAL = re.compile(r"\b(?:финансов\w*\s+директор\w*|поручител\w*|залогодател\w*|"
                       r"иностранн\w+\s+контрагент\w*|комплаенс\w*)\b", re.I)
_UNSPECIFIED_SUPPLY = re.compile(
    r"(?:сколько(?:\s+у\s+нас)?\s+дней\s+на\s+оплату|како[йв]\s+срок\s+оплаты)"
    r"\s+по\s+(?:нашему\s+)?договору\s+поставки[.?!\s]*", re.I)


def business_request(prepared):
    """Не поручаем модели переписывать суммы и даты самодостаточного вопроса."""
    msg = prepared["current_message"]
    q = msg["content"].strip()
    if not prepared["history"] and _UNSPECIFIED_SUPPLY.fullmatch(q):
        data = dict(status="needs_clarification", relation_to_history="unclear", standalone_question=q,
                    subquestions=[q], search_queries=[], facts=[], missing_information=[dict(
                        item="Договор поставки", reason="У разных поставщиков могут быть разные сроки.",
                        blocking=True)], clarifying_question="Укажите, пожалуйста, номер договора поставки или название поставщика.")
        return validate_analysis(json.dumps(data, ensure_ascii=False), prepared), "unspecified_supply"
    if (len(q) > 1000 or len(msg["id"]) > 100 or _CONTRACT.search(q) or not _APPROVAL.search(q)
            or not re.search(r"\bдоговор\w*\b", q, re.I) or not _PERIOD.search(q)
            or not re.search(r"«[^»\n]+»|\bрегламент\w*\b", q, re.I)
            or re.search(r"\b(?:вместо|поправка|уточнение|по этому|ранее|как выше|стать[ияею]|кодекс\w*)\b", q, re.I)):
        return None
    facts = []
    for name, pattern in (("period", _PERIOD), ("amount", _CALC_FIELDS["amount"])):
        for match in pattern.finditer(q):
            if len(facts) >= 16 or len(match.group()) > 600:
                return None
            facts.append(dict(field=name, value=match.group(), quote=match.group(),
                              source_kind="user_text", source_message_id=msg["id"]))
    data = dict(status="ready_for_retrieval", relation_to_history="new_task", standalone_question=q,
                subquestions=[q], search_queries=[q], facts=facts,
                missing_information=[], clarifying_question=None)
    return validate_analysis(json.dumps(data, ensure_ascii=False), prepared), "dated_approval"


def route_document_request(analysis, question):
    """Прямой запрос условия одного договора можно искать даже при возражении B.

    Возвращает исходный разбор для неоднозначностей и вопросов о фактах сделки.
    Номер в вопросе не подтверждает наличие договора в базе.
    """
    if analysis["status"] != "needs_clarification" or len(question) > 1000:
        return analysis
    if not _unique_number(question) or not _RULE_REQUEST.search(analysis["clarifying_question"]):
        return analysis
    # Только исходный текст пользователя. Не ищем по предложенной моделью
    # формуле и не превращаем недостающие условия договора в факты.
    return dict(analysis, status="ready_for_retrieval", standalone_question=question,
                search_queries=[question], clarifying_question=None,
                missing_information=[dict(m, blocking=False) for m in analysis["missing_information"]
                                     if not _RULE_REQUEST.search(m["item"])])


def prepare_model_input(prepared):
    """Проверяем снимок A; реплики передаём как данные с исходными ID."""
    if not isinstance(prepared, dict):
        raise ValueError("Нужен словарь, возвращённый handle_user_message блока A")
    for key in ("request_id", "conversation_id"):
        if not isinstance(prepared.get(key), str) or not prepared[key].strip():
            raise ValueError(f"Нет {key}")
    history, current = prepared.get("history"), prepared.get("current_message")
    if not isinstance(history, list) or not isinstance(current, dict):
        raise ValueError("Нужны history и current_message из блока A")
    messages, identifiers = [], set()
    for message in [*history, current]:
        if (not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("id"), str) or not message["id"].strip()
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Неверная реплика в снимке A")
        if message["id"] in identifiers:
            raise ValueError("Повтор ID реплики: не добавляй текущий вопрос в history")
        identifiers.add(message["id"])
        messages.append({key: message[key] for key in ("id", "role", "content")})
    if current["role"] != "user" or current.get("request_id") != prepared["request_id"]:
        raise ValueError("Текущая реплика должна быть пользовательским сообщением этого запроса")
    forms = prepared.get("explicit_context", {})
    if not isinstance(forms, dict):
        raise ValueError("explicit_context должен быть словарём")
    return {"messages": messages, "explicit_context": {key: value for key, value in forms.items()
                                                       if value is not None}}


def build_messages(model_input, repair_error=None):
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    schema_text = json.dumps(ANALYSIS_SCHEMA, ensure_ascii=False, separators=(",", ":"))
    data = dict(model_input)
    if repair_error is not None:
        # Повтор анализирует те же исходные данные, не добавляя выдуманные факты.
        # Не пересылаем длинный ошибочный черновик и не пишем его в историю диалога.
        data["previous_validation_error"] = repair_error
        if "needs_clarification" in repair_error and "blocking=true" in repair_error:
            data["previous_validation_error"] += (
                " Если поиск возможен, верни ready_for_retrieval, непустой search_queries и "
                "clarifying_question=null. Уточняй только при реальной неоднозначности.")
    return [{"role": "system", "content": prompt + schema_text},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]


def input_size_bound(messages, num_predict):
    # Консервативный барьер размера по UTF-8 байтам для byte-level токенизатора
    # Qwen; добавляем резерв для обёртки чата. Это не точный подсчёт токенов.
    # Длинную историю не обрезаем молча: вместо этого вернём input_too_long.
    return sum(len(message["content"].encode("utf-8")) for message in messages) + 512 + num_predict


def analyze_request(prepared, settings=None, client=None, *, contract_search=False):
    """Проверяет явный запрос, иначе вызывает модель с одним повтором при ошибке формата.

    report['state'] == 'ok' означает, что формат и цитаты прошли проверки.
    Смысловая правильность отдельно оценивается на примерах. Веса не обучаются.
    """
    settings = settings or (client.settings if client is not None else Settings())
    client = client or OllamaClient(settings)
    if client.settings != settings:
        raise ValueError("Настройки клиента и отчёта должны совпадать")
    model_input = prepare_model_input(prepared)
    prompt_bytes = PROMPT_PATH.read_bytes()
    started = perf_counter()
    report = {
        "request_id": prepared["request_id"], "conversation_id": prepared["conversation_id"],
        "source_message_id": prepared["current_message"]["id"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION, "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "settings": asdict(settings), "input": model_input,
        "state": "pending", "analysis": None, "error": None, "attempts": [],
    }
    direct = direct_calculation(prepared)
    if direct is not None:
        report.update(state="ok", analysis=direct, routing={"reason": "explicit_calculation_inputs"},
                      elapsed_seconds=round(perf_counter() - started, 4))
        return report
    if contract_search:
        routed = comparison_request(prepared) or contract_request(prepared) or business_request(prepared)
        if routed is not None:
            analysis, reason = routed
            report.update(state="ok", analysis=analysis, routing={"reason": reason},
                          elapsed_seconds=round(perf_counter() - started, 4))
            return report
    repair_error = None
    for attempt_number in (1, 2):
        messages = build_messages(model_input, repair_error)
        bound = input_size_bound(messages, settings.num_predict)
        if bound > settings.num_ctx:
            report.update(state="input_too_long", error=(
                f"Ввод и резерв ответа превышают консервативный лимит: {bound} > {settings.num_ctx}. "
                "История не отправлена частично. Начни новую задачу через /new либо увеличь --num-ctx."
            ))
            break
        attempt = {"number": attempt_number, "input_size_bound": bound}
        attempt_start = perf_counter()
        try:
            response = client.chat(messages, ANALYSIS_SCHEMA)
        except OllamaError as error:
            attempt.update(elapsed_seconds=round(perf_counter() - attempt_start, 4), error=str(error))
            report["attempts"].append(attempt)
            report.update(state="generation_truncated" if isinstance(error, GenerationTruncated) else "ollama_error",
                          error=str(error))
            break
        raw = response["message"]["content"]
        attempt.update(
            elapsed_seconds=round(perf_counter() - attempt_start, 4), raw_response=raw,
            metrics={key: response[key] for key in ("model", "done_reason", "total_duration", "load_duration",
                     "prompt_eval_count", "eval_count", "prompt_eval_duration", "eval_duration") if key in response},
        )
        report["attempts"].append(attempt)
        try:
            analysis = validate_analysis(raw, prepared)
        except AnalysisValidationError as error:
            repair_error = str(error)
            attempt["validation_error"] = repair_error
            report.update(state="validation_failed", error=repair_error)
        else:
            routed = route_document_request(analysis, model_input["messages"][-1]["content"])
            if routed is not analysis:
                report["routing"] = {"reason": "search_contract_before_requesting_provision",
                                     "original_clarification": analysis["clarifying_question"]}
                analysis = routed
            report.update(state="ok", analysis=analysis, error=None)
            break
    report["elapsed_seconds"] = round(perf_counter() - started, 4)
    return report


def display_report(report, *, as_json=False):
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if report["state"] != "ok":
        print("Блок B не завершён:", report["state"])
        print(report["error"])
        return
    result = report["analysis"]
    print("\nРазбор вопроса блоком B")
    print("Статус:", result["status"])
    print("Связь с историей:", result["relation_to_history"])
    print("Самостоятельный вопрос:", result["standalone_question"])
    print("Что требуется установить:")
    for item in result["subquestions"]:
        print(" -", item)
    if result["facts"]:
        print("Сообщённые пользователем сведения (не подтверждены документами):")
        for fact in result["facts"]:
            print(f" - {fact['field']}: {fact['value']}; реплика {fact['source_message_id']}")
    if result["missing_information"]:
        print("Недостающие сведения:")
        for item in result["missing_information"]:
            label = "уточнить до поиска" if item["blocking"] else "возможно понадобится после поиска"
            print(f" - {item['item']} ({label}): {item['reason']}")
    if result["status"] == "needs_clarification":
        print("\nУточнение:", result["clarifying_question"])
    else:
        print("Запросы для будущего блока поиска:")
        for query in result["search_queries"]:
            print(" -", query)
    print(f"Время: {report['elapsed_seconds']:.2f} с; вызовов модели: {len(report['attempts'])}.")
