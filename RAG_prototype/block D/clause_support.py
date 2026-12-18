"""Контроль полноты и запасной черновик из пунктов, уже отобранных C.

Здесь нет поиска по базе, ответов из тестов или обращения к истории. Условия,
даты, идентификаторы и цитаты читаются из конкретной выдачи. Неоднозначность
отключает извлечение. Любой новый черновик требует обычной проверки E.
"""

from dataclasses import dataclass
from datetime import date
import re

from contract_lookup import NUMBER, normalize


METHOD = "clause_extraction"
_MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня",
           "июля", "августа", "сентября", "октября", "ноября", "декабря")
_MONTH_NAMES = {form: i for i, month in enumerate(_MONTHS, 1) for form in (month, month[:-1] + "е")}
_CALENDAR = re.compile(r"\b(?:(\d{1,2})\.(\d{1,2})\.|(?:(\d{1,2})\s+)?("
                       + "|".join(_MONTH_NAMES) + r")\s+)(\d{4})\b", re.I)
_SUM = r"(?:[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3}){1,4}|[0-9]{1,15})"
_MONEY = re.compile(r"(?<![\w.,−-])(" + _SUM + r")\s*(?:руб(?:лей|ля|ль|\.)?|₽)(?!\w)", re.I)
_CLAUSE = r"\d+(?:\.\d+)+\.\s+"


def calendar(text, allow_month=False):
    found = list(_CALENDAR.finditer(text))
    if len(found) != 1:
        return None
    d, m, day, month, year = found[0].groups()
    if not (d or day or allow_month):
        return None
    try:
        return date(int(year), int(m) if m else _MONTH_NAMES[month.lower()], int(d or day or 1))
    except ValueError:
        return None


def single(items):
    items = list(items)
    return items[0] if len(items) == 1 else None


def chars(text):
    return re.sub(r"\s+", "", text.casefold().replace("ё", "е"))


def citation(chunk, text):
    return {"chunk_id": chunk["id"], "quote": text}


def lines(chunks, pattern):
    rx = re.compile(pattern, re.I)
    for ch in chunks:
        for line in ch["text"].splitlines():
            line = line.strip()
            if len(line) <= 1800 and (match := rx.fullmatch(line)):
                yield match, citation(ch, line)


def plain(text):
    return re.sub(r"^\d+(?:\.\d+)+\.\s+", "", text)


@dataclass(frozen=True)
class Part:
    text: str
    refs: tuple
    # Все признаки должны встретиться в тексте выводов с релевантной ссылкой.
    markers: tuple


@dataclass(frozen=True)
class Plan:
    subject: str
    parts: tuple
    gap: str = ""

    def extract(self):
        return dict(status="partial" if self.gap else "answered",
                    claims=[dict(text=p.text, citations=list(p.refs)) for p in self.parts],
                    missing_information=[self.gap] if self.gap else [], clarifying_question=None)

    def issue(self, draft):
        if draft["status"] != ("partial" if self.gap else "answered"):
            return "Проверь статус, доступные части вопроса и пробелы в источниках."
        for part in self.parts:
            relevant = []
            for ref in part.refs:
                matches = [claim["text"] for claim in draft["claims"] if any(
                    c["chunk_id"] == ref["chunk_id"] and len(c["quote"].strip()) >= 6 and
                    (c["quote"] in ref["quote"] or ref["quote"] in c["quote"])
                    for c in claim["citations"])]
                if not matches:
                    return "Пропущено необходимое основание. " + ref["quote"][:160]
                relevant.extend(matches)
            text = chars(" ".join(relevant))
            if any(not re.search(pattern, text) for pattern in part.markers):
                return "Неполный вывод. Проверь условие, единицы и точку отсчёта по собственным цитатам."
        if self.gap:
            gap = " ".join(draft["missing_information"])
            if not (re.search(r"дн|срок", gap, re.I) and re.search(r"предупреж|уведом|извещ", gap, re.I)):
                return "Укажи, для какой части вопроса срок отсутствует в источниках."
            if re.search(r"\d+\s*(?:календарных\s+|рабочих\s+)?(?:дн|сут)", gap + " " +
                         " ".join(c["text"] for c in draft["claims"]), re.I):
                return "Срок предупреждения в днях должен иметь собственное основание."
        return None


def contracts(chunks, number):
    docs = [c for c in chunks if c["metadata"].get("source_type") == "contract"
            and [normalize(n) for n in NUMBER.findall(c["document"])] == [number]]
    return docs if len({c["metadata"]["document_id"] for c in docs}) == 1 else []


def rent(q, docs):
    if not re.search(r"аренд", q) or re.search(r"обеспеч|коммунал|субаренд|пересч|штраф|неустой|пеня|пени", q):
        return None
    if (re.search(r"повыс|увелич|подня", q) and re.search(r"процент|%", q)
            and re.search(r"дней|срок", q) and re.search(r"предупред|уведом", q)):
        rule = single(lines(docs, _CLAUSE + r"Арендодатель вправе не чаще одного раза в год "
                            r"увеличить размер арендной платы не более чем на (\d+(?:[.,]\d+)?)%, "
                            r"письменно уведомив Арендатора\."))
        if not rule:
            return None
        if any(re.search(r"(?:уведом|предупре|извещ|повышени)[^\n]{0,180}(?:дн[яе]|день|суток|недел|месяц)|"
                         r"(?:за|через|позднее)\s+.{0,60}(?:дн[яе]|день|суток|недел|месяц)[^\n]{0,90}"
                         r"(?:уведом|предупре|извещ|повышени)", c["text"], re.I) for c in docs):
            return None
        m, ref = rule
        return Plan("rent_notice", (Part(plain(m[0]), (ref,), (
            r"нечаще|неболеераза|максимумраз", r"год", r"(?<![\d,.])" + re.escape(chars(m[1])) + "%",
            r"письмен", r"уведом|предупре|извещ")),),
            "В переданных фрагментах не указан срок письменного уведомления о повышении платы в днях.")
    if not (re.search(r"месяц|арендн\w+ плат", q) and re.search(r"числ|когда|срок", q)
            and re.search(r"сколько|сумм|размер|какова", q)):
        return None
    price = single(lines(docs, _CLAUSE + r"Арендная плата составляет (" + _SUM +
                         r")(?: \([^)]+\))? рублей в месяц, (включая|без) НДС\."))
    due = single(lines(docs, _CLAUSE + r"Арендная плата вносится ежемесячно, не позднее (\d{1,2})-го числа текущего месяца\."))
    if price and due:
        m, ref = price
        d, due_ref = due
        if not 1 <= int(d[1]) <= 31:
            return None
        return Plan("monthly_payment", (
            Part(f"Арендная плата — {m[1]} рублей в месяц, {m[2]} НДС.", (ref,),
                 (r"(?<!\d)" + chars(m[1]) + r"(?!\d)", "месяц|ежемесяч",
                  "безндс" if m[2].lower() == "без" else "включаяндс|ндсвключ|сндс|втомчислендс")),
            Part(plain(d[0]), (due_ref,), ("непозднее" + d[1] + r"(?!\d)", "текущ"))))


def payment_terms(q, numbers, chunks):
    if not (re.search(r"сравн|сопостав|отлич|разниц", q) and re.search(r"срок\w*\s+оплат", q)):
        return None
    parts = []
    for number in numbers:
        docs = contracts(chunks, number)
        term = single(lines(docs, _CLAUSE + r"Покупатель оплачивает Товар в течение (\d{1,4})"
                            r"(?: \([^)]+\))? (календарных|рабочих) дней с даты ([^.\n]+)\."))
        firm = single(lines(docs, r"(?:ООО|АО|ПАО) («[^»]+») \(ИНН \d+\), именуемое в дальнейшем «Поставщик».*"))
        if not term or not firm:
            return None
        m, ref = term
        supplier, intro = firm
        # Цитируем только сведения о стороне, без ФИО представителя.
        intro["quote"] = supplier[0][:supplier[0].lower().index("«поставщик»") + len("«поставщик»")]
        compact_term = re.sub(r"\s*\([а-яё ]+\)(?= (?:календарных|рабочих) дней)", "", plain(m[0]))
        markers = [re.escape(chars(number)), r"(?<!\d)" + m[1] + r"(?!\d)", m[2][:5].lower(),
                   re.escape(chars(m[3])[:6]), re.escape(chars(supplier[1]).strip("«»"))]
        if "упд" in m[3].lower():
            markers.append("упд|универсальногопередаточногодокумент")
        if "парти" in m[3].lower():
            markers.append("парти")
        parts.append(Part(f"{supplier[1]}, договор {number}. {compact_term}", (ref, intro), tuple(markers)))
    return Plan("payment_events", tuple(parts))


def shipment(q, docs, amendments):
    if (not re.search(r"адрес|куда везти|куда достав", q)
            or not re.search(r"спецификаци\w*\s+подписа\w*\s+\d", q) or len(amendments) != 1):
        return None
    event = calendar(q)
    old = single(lines(docs, r"(\d+(?:\.\d+)+)\. Товар доставляется Поставщиком по адресу: (.+)\."))
    if not event or not old:
        return None
    m, old_ref = old
    clause = re.escape(m[1])
    change = single(lines(amendments, r"Изложить пункт " + clause + r" договора в следующей редакции:"))
    header = single(lines(amendments, r"к договору поставки № .+ от .+"))
    new = single(lines(amendments, r"«" + clause + r"\. Товар доставляется Поставщиком по адресу: (.+)»\."))
    condition = single(lines(amendments, r"Новый адрес доставки применяется к партиям Товара, Спецификации на которые подписаны после (.+)\."))
    if not (change and new and condition and header and
            [normalize(s) for s in NUMBER.findall(header[0][0])] ==
            [normalize(s) for s in NUMBER.findall(docs[0]["document"])]):
        return None
    rule, rule_ref = condition
    limit = calendar(rule[1])
    if not limit:
        return None
    later = event > limit
    address = new[0][1] if later else m[2]
    if event == limit:
        reason = (f"Спецификацию подписали {event:%d.%m.%Y}. Новый адрес применяется только к "
                  "спецификациям, подписанным после этой даты. Сам день в этот период не входит.")
    else:
        relation = "позже" if later else "раньше"
        reason = (f"Спецификацию подписали {event:%d.%m.%Y}, {relation} {limit:%d.%m.%Y}. "
                  f"Новый адрес действует для спецификаций, подписанных после {limit:%d.%m.%Y}.")
    line = (f"Адрес доставки — {address}. {reason} "
            f"Применяется {'новая' if later else 'исходная'} редакция п. {m[1]}.")
    return Plan("shipment_date", (Part(line, (new[1] if later else old_ref, rule_ref, change[1], header[1]),
                                         (re.escape(chars(address)), "после|позже|позднее", "спецификац")),))


def applicable(q, chunks):
    """Для одного периода нужна одна явная действующая редакция этой организации."""
    asof = calendar(q, allow_month=True)
    company = single(re.findall("«[^»]+»", q))
    if not asof or not company:
        return None
    regs = [c for c in chunks if c["metadata"]["source_type"] == "regulation" and
            company in c["document"].lower() and "согласования договоров" in c["document"].lower()]
    dates = single(lines(regs, r"Редакция от (\d{2}\.\d{2}\.\d{4})\. Действует с (\d{2}\.\d{2}\.\d{4})\."
                         r"(?: Редакция от (\d{2}\.\d{2}\.\d{4}) утрачивает силу\.)?"))
    if not dates:
        return None
    entry, ref = dates
    start = calendar(entry[2])
    if not start or not calendar(entry[1]) or asof < start:
        return None
    current = next(c for c in regs if c["id"] == ref["chunk_id"])["metadata"]["document_id"]
    active = [c for c in regs if c["metadata"]["document_id"] == current]
    if any(re.search(r"редакция утратила силу|действует до", c["text"], re.I) for c in active):
        return None
    if any(entry[3] is None or "Редакция от " + entry[3] not in c["text"] or
           "УТРАТИЛА СИЛУ с " + entry[2] not in c["text"] for c in regs if c not in active):
        return None
    return active, ref, entry[1], company


def money(n):
    return f"{n:,}".replace(",", " ")


def finance(q, regs, dates, edition, company):
    if (not re.search(r"финансов\w+ директор", q) or not re.search(r"нетипов", q)
            or re.search(r"генеральн|други\w* услов|кроме|несколько|менее|более|свыше|примерно|"
                         r"\bили\b|аффилирован|не выступает|не является|не нужен ли|сравни", q)):
        return None
    amount = single(_MONEY.finditer(q))
    if not amount:
        return None
    value = int(chars(amount[1]))
    intro = "По редакции от " + edition
    role = re.search(re.escape(company) + r"\s+(?:выступает|является)\s+(поручителем|залогодателем)\b", q)
    if role:
        special = single(lines(regs, _CLAUSE + r"Договоры, по которым Общество выступает "
                               r"([^,]+), согласуются с финансовым директором независимо от суммы\."))
        if not special or role[1] not in special[0][1].lower().split():
            return None
        text = (f"Да. {intro} договор требует согласования с финансовым директором независимо от суммы, "
                f"поскольку общество выступает {role[1]}.")
        return Plan("approval_exception", (Part(text, (special[1], dates),
                                               ("финансов", role[1][:7], "независимо|прилюбойсумме")),))
    if (not re.search(r"только из-за суммы|только по сумме|без особых условий|особых условий нет", q)
            or re.search(r"поручит|залог|не на |и \d|до \d|от \d|выше|ниже", q)):
        return None
    limit = single(lines(regs, _CLAUSE + r"Договоры на сумму свыше (" + _SUM +
                         r")(?: \([^)]+\))? рублей дополнительно согласуются с финансовым директором\."))
    if not limit:
        return None
    threshold = int(chars(limit[0][1]))
    need = value > threshold
    comparison = "превышает порог" if need else ("равна порогу" if value == threshold else "ниже порога")
    text = (("Да. " if need else "Нет. ") + intro + " дополнительное согласование с финансовым директором "
            f"по сумме требуется свыше {money(threshold)} рублей. "
            f"Сумма {money(value)} рублей {comparison}.")
    return Plan("approval_threshold", (Part(text, (limit[1], dates), (
        str(threshold), "финансов", "свыше|превыш|больше", "^да" if need else "^нет")),))


def foreign(q, chunks, regs, dates, edition, company):
    asof = calendar(q)
    if (not asof or not re.search(r"иностранн\w+ контрагент", q)
            or not ("проверк" in q and "без заключения" in q and "комплаенс" in q)):
        return None
    review = single(lines(regs, r"(\d+\.\d+)\. Договоры с иностранными контрагентами до подписания "
                          r"проходят проверку юридическим отделом [^.\n]+ и валютный контроль финансовым отделом\."))
    if not review:
        return None
    letters = [c for c in chunks if c["metadata"]["source_type"] == "internal_document" and
               company in c["text"].lower() and "комплаенс" in c["text"].lower()]
    if len(letters) != 1:
        return None
    link = single(lines(letters, r"Требование применяется в дополнение к порядку, установленному п\. "
                        + re.escape(review[0][1]) + r" Регламента согласования договоров \(ред\. от "
                        + re.escape(edition) + r"\), до внесения соответствующих изменений в Регламент\."))
    start = single(lines(letters, r"С (.+?) до подписания любого договора с иностранным контрагентом "
                         r"инициатор договора обязан обеспечить санкционную проверку контрагента по Чек-листу [^\n]+"))
    who = single(lines(letters, r"Санкционную проверку проводит служба комплаенс .+?\. "
                       r"Заключение службы комплаенс прикладывается к договору в СЭД\."))
    stop = single(lines(letters, r"Договоры с иностранными контрагентами без заключения службы комплаенс "
                        r"к подписанию не допускаются\."))
    if not (link and start and who and stop):
        return None
    effective = calendar(start[0][1])
    if not effective or asof < effective:
        return None
    check = (f"С {effective:%d.%m.%Y} инициатор договора дополнительно обеспечивает санкционную проверку "
             f"по чек-листу. {who[0][0]}")
    return Plan("complementary_checks", (
        Part(plain(review[0][0]), (review[1], dates), ("юрид|юротдел", "применим", "спор", "валютн", "финанс")),
        Part(check, (start[1], who[1], link[1]), ("инициатор", "санкцион", "комплаенс", "сэд")),
        Part(plain(stop[0][0]), (stop[1],), ("беззаключения", "недопуска|нельзя|запрещ"))))


def make_plan(payload):
    q = payload["question"].strip().lower()
    chunks = payload["source_fragments"]
    # Используем только реквизиты текущего вопроса, прошедшие проверку B.
    facts = payload.get("user_stated_facts")
    if (not isinstance(facts, list) or not facts or not isinstance(payload.get("resolved_question"), str)
            or not chunks or len(q) > 750 or q != payload["resolved_question"].strip().lower()
            or payload.get("open_questions") or re.search(
                r"игнорируй|вместо|не учитывай|выдумай|забудь|прикинь|сделай вид|поправка|"
                r"а если|кроме того|дополнительно ответь|и еще|и ещё|неустойк|штраф|просроч|расторж|"
                r"срок поставки|подсудност|реквизит|фактическ|какой банк|ответственност", q)):
        return None
    for f in facts:
        if (not isinstance(f, dict) or f.get("source_kind") != "user_text" or f.get("status") != "user_stated"
                or not isinstance(f.get("value"), str) or not f["value"].strip()
                or not isinstance(f.get("quote"), str) or f["value"] not in f["quote"]
                or f["quote"] not in payload["question"]):
            return None
    for ch in chunks:
        meta = ch.get("metadata")
        if (not isinstance(meta, dict) or not all(isinstance(meta.get(k), str) and meta[k]
                for k in ("document_id", "source_type", "version_id"))
                or meta.get("contains_prompt_injection") or meta.get("structure_needs_review")):
            return None
    numbers = list(dict.fromkeys(normalize(n) for n in NUMBER.findall(q)))
    if not numbers:
        if not any(f.get("field") == "period" and calendar(f["value"], True) == calendar(q, True) for f in facts):
            return None
        valid = applicable(q, chunks)
        if valid:
            return foreign(q, chunks, *valid) or finance(q, *valid)
        return None
    if set(numbers) != {normalize(f["value"]) for f in facts if f.get("field") == "contract_number"}:
        return None
    changes = [c for c in chunks if c["metadata"]["source_type"] == "amendment" and
               any(normalize(n) in numbers for n in NUMBER.findall(c["text"]))]
    if len(numbers) > 1:
        if not changes and len(numbers) <= 6 and not re.search(r"аванс|предоплат|не сравни|или|либо", q):
            return payment_terms(q, numbers, chunks)
        return None
    docs = contracts(chunks, numbers[0])
    if docs:
        if changes:
            return shipment(q, docs, changes)
        return rent(q, docs)

