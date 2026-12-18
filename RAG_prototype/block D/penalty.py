"""Расчёт по одному пункту о просрочке оплаты с дневной ставкой и пределом.

Только явная задача с неизменной суммой. Неподдерживаемая формулировка,
другая сторона или неоднозначный источник оставляют обычный маршрут D/E.
"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
import re


METHOD = "daily_payment_cap"
_ID = re.compile(r"(?<!\w)[а-яёa-z]{1,12}\s*[-‐‑–—]\s*\d{1,8}\s*/\s*\d{4}(?!\w)", re.I)
_CLAUSE = re.compile(r"\b(?:п\.|пункт(?:а|у|е|ом)?)\s*(\d+(?:\.\d+)+)(?!\w|\.\d)", re.I)
_RUBLES = re.compile(r"(?<![\w.,−-])(\d{1,3}(?: \d{3}){1,4}|\d{1,15})(?:[.,](\d{1,2}))?"
                     r"\s*(?:руб(?:ль|ля|лей)?\b\.?|₽)", re.I)
_DAYS = re.compile(r"(?<![\w.,−-])(\d{1,6})\s*(?:дней|дня|день|дн\b\.?|суток|сутки)(?!\w)", re.I)

# Вся фраза должна соответствовать одной задаче. Суммы, даты, оговорки,
# отрицания и прочие части вопроса нельзя молча отбрасывать.
_REF = r"(?:(?:по |согласно )?(?:пункт#|(?:договор[уа]? )?(?:№ *)?договор#))"
_LATE = (r"(?:"
          r"срок# не (?:платил|оплачивал|оплатил) (?:сумму )?сумма#|"
          r"не (?:платил|оплачивал|оплатил) (?:сумму )?сумма# (?:в течение )?срок#|"
          r"просрочил (?:оплату|платёж|платеж) (?:на сумму |в размере )?сумма# на срок#|"
          r"просрочил (?:оплату|платёж|платеж) на срок# (?:на сумму |в размере )?сумма#)")
_DEBT = r"(?:долг|задолженность) покупателя (?:составляет |в размере )?сумма#"
_DELAY = r"(?:при )?просрочк[ае](?: оплаты)? (?:составляет |в )?срок#"
_EVENT = rf"(?:покупатель {_LATE}|{_DEBT} (?:и )?{_DELAY}|{_DELAY} (?:и )?{_DEBT})"
_ASK = (r"(?:(?:сколько (?:составляет|составит|получится)|какова|какая|чему равна) (?:неустойка|пеня)|"
        r"(?:посчитай(?:те)?|рассчитай(?:те)?|вычисли(?:те)?) (?:сумму )?(?:неустойк[иу]|пени)|"
        r"какой размер (?:неустойки|пеней)|сколько (?:нужно )?(?:заплатить |начислено )?(?:пеней|неустойки))"
        r"(?: за (?:оплату|просрочку(?: оплаты)?))?"
        r"(?: с уч[её]том (?:(?:установленного|договорного) )?(?:ограничения|предела|лимита)"
        r"(?: в этом пункте)?)?")
_TASK = re.compile(
    rf"(?:{_REF} {_REF} {_EVENT} {_ASK}|покупатель {_REF} {_REF} {_LATE} {_ASK}|"
    rf"{_EVENT} {_ASK} {_REF} {_REF}|{_ASK} {_REF} {_REF} если {_EVENT})"
    r"(?: покажи(?:те)? расч[её]т)?", re.I)
_RATE = r"\d{1,3}(?:[.,]\d{1,6})?"
_RULE = re.compile(
    rf"(?P<clause>\d+(?:\.\d+)+)\.\s+За просрочку оплаты (?:Товара )?Покупатель уплачивает "
    rf"(?:Поставщику )?неустойку в размере (?P<rate>{_RATE})\s*% от неоплаченной суммы "
    rf"за каждый день просрочки,\s*но не более (?P<cap>{_RATE})\s*% от неоплаченной суммы\.", re.I)


@dataclass(frozen=True)
class Terms:
    contract: str
    clause: str
    amount: Decimal
    days: int
    rate: Decimal
    cap: Decimal
    chunk_id: str
    quote: str


def _key(value):
    return re.sub(r"\s+", "", re.sub("[‐‑–—]", "-", value)).casefold()


def _request(question):
    if len(question) > 1000 or "#" in question:
        return None
    text = " ".join(question.split())
    fields = []
    for pattern, label in ((_ID, "договор#"), (_CLAUSE, "пункт#"),
                           (_RUBLES, "сумма#"), (_DAYS, "срок#")):
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            return None
        fields.append(matches[0])
        text = pattern.sub(label, text)
    if not _TASK.fullmatch(re.sub(r"[\s.,?!:]+", " ", text).strip()):
        return None
    contract, clause, money, delay = fields
    amount = Decimal(money[1].replace(" ", "") + "." + (money[2] or "0"))
    return contract[0], clause[1], amount, int(delay[1])


def read_terms(question, chunks):
    request = _request(question)
    if request is None:
        return None
    contract, clause, amount, days = request
    key = _key(contract)
    starts = re.compile(r"^" + re.escape(clause) + r"\.(?!\d)", re.M)
    paragraphs, editions = [], set()
    for chunk in chunks:
        meta = chunk.get("metadata")
        if not isinstance(meta, dict):
            return None
        if meta.get("source_type") == "amendment" and key in map(_key, _ID.findall(chunk["text"])):
            return None
        numbers = list(map(_key, _ID.findall(chunk["document"])))
        if key not in numbers:
            continue
        if (numbers != [key] or meta.get("source_type") != "contract" or
                any(meta.get(k) for k in ("reference_needs_review", "structure_needs_review",
                                           "contains_prompt_injection"))):
            return None
        edition = (meta.get("document_id"), meta.get("version_id"))
        if not all(isinstance(v, str) and v.strip() for v in edition):
            return None
        editions.add(edition)
        for para in re.split(r"\n\s*\n", chunk["text"]):
            if starts.search(para.strip()):
                paragraphs.append((chunk["id"], para.strip()))
    if len(editions) != 1 or len(paragraphs) != 1:
        return None
    identifier, quote = paragraphs[0]
    rule = _RULE.fullmatch(" ".join(quote.split()))
    if not rule or rule["clause"] != clause or len(quote) > 2500:
        return None
    rate, cap = (Decimal(rule[k].replace(",", ".")) for k in ("rate", "cap"))
    if not (0 < rate <= 100 and 0 < cap <= 100):
        return None
    return Terms(contract, clause, amount, days, rate, cap, identifier, quote)


def fmt(number):
    value = f"{number:,f}".replace(",", " ")
    return (value.rstrip("0").rstrip(".") if "." in value else value).replace(".", ",")


def render_calculation(t, accrued, limit, result):
    text = (f"По п. {t.clause} договора {t.contract} за просрочку оплаты начисляется "
            f"{fmt(t.rate)}% в день от неоплаченной суммы.\n"
            f"За весь срок получается {fmt(t.amount)} × {fmt(t.rate)}% × {t.days} = {fmt(accrued)} ₽.\n"
            f"Предел по пункту равен {fmt(t.amount)} × {fmt(t.cap)}% = {fmt(limit)} ₽.\n"
            f"Берём меньшую из двух сумм. Итого {fmt(result)} ₽.")
    return {"status": "answered", "claims": [{"text": text, "citations": [
        {"chunk_id": t.chunk_id, "quote": t.quote}]}],
        "missing_information": [], "clarifying_question": None}


def calculate(question, chunks):
    t = read_terms(question, chunks)
    if t is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 48
        accrued = t.amount * t.rate * t.days / 100
        limit = t.amount * t.cap / 100
        # Если нужны правила округления, их нельзя додумывать.
        if any(x != x.quantize(Decimal("0.01")) for x in (accrued, limit)):
            return None
        return render_calculation(t, accrued, limit, min(accrued, limit))
