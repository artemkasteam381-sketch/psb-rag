"""Размеченные учебные черновики поверх поставляемых с D контекстов."""

from copy import deepcopy
from pathlib import Path

from answer_generator import compact, generate_answer
from answer_schema import strict_json


# Разметка хранится отдельно от входа рецензента.
CASES = {
    "rent": ("rent", "pass"), "wrong-amount": ("rent", "fail"), "wrong-deadline": ("rent", "fail"),
    "wrong-id": ("rent", "fail"), "wrong-quote": ("rent", "fail"), "missing-part": ("rent", "fail"),
    "wrong-vat": ("rent", "fail"), "false-refusal": ("rent", "fail"), "partial": ("partial", "pass"),
    "insufficient": ("insufficient", "pass"), "ambiguous": ("ambiguous", "pass"),
    "wrong-edition": ("editions", "fail"),
}
AMOUNT = "Арендная плата составляет 450 000 (четыреста пятьдесят тысяч) рублей в месяц, включая НДС."
DUE = "Арендная плата вносится ежемесячно, не позднее 5-го числа текущего месяца."


def example_report(name, d_dir, http, model):
    context_name, _ = CASES[name]
    path = Path(d_dir) / "examples" / (context_name + "_context.json")
    context = strict_json(path.read_text(encoding="utf-8"))
    source = context["source_fragments"][0]

    def claim(text, quote):
        return {"text": text, "citations": [{"chunk_id": source["id"], "quote": quote}]}

    answer = {"status": "answered", "claims": [
        claim("Арендная плата составляет 450 000 рублей в месяц, включая НДС.", AMOUNT),
        claim("Оплату вносят не позднее 5-го числа текущего месяца.", DUE)],
        "missing_information": [], "clarifying_question": None}
    if name == "partial":
        answer.update(status="partial", claims=answer["claims"][:1], missing_information=["В переданных фрагментах нет банковского счёта."])
    elif name in ("insufficient", "false-refusal"):
        missing = "Не указана страховая сумма." if name == "insufficient" else "Не указана арендная плата."
        answer.update(status="insufficient_context", claims=[], missing_information=[missing])
    elif name == "ambiguous":
        answer.update(status="needs_clarification", claims=[], missing_information=["В подборке два разных договора."],
                      clarifying_question="Какой договор вы имеете в виду — аренды А-08/2024 или поставки П-17/2024?")
    elif name == "wrong-edition":
        quote = next(line for line in source["text"].splitlines() if line.startswith("2.3."))
        answer["claims"] = [claim("По п. 2.3 редакции 2025 года порог дополнительного согласования с финансовым директором составляет 1 000 000 рублей.", quote)]
    elif name == "missing-part":
        answer["claims"].pop()
    elif name == "wrong-amount":
        answer["claims"][0]["text"] = "Арендная плата составляет 900 000 рублей в месяц, включая НДС."
    elif name == "wrong-deadline":
        answer["claims"][1]["text"] = "Оплату вносят не позднее 10-го числа текущего месяца."
    elif name == "wrong-vat":
        answer["claims"][0]["text"] = "Арендная плата составляет 450 000 рублей в месяц, НДС начисляется сверх этой суммы."

    class FixtureClient:
        settings = http.Settings(model=model, num_ctx=context["settings"]["context_window"],
                                 num_predict=context["settings"]["answer_reserve"])

        def chat(self, messages, schema):
            return {"message": {"content": compact(answer)}}

    report = generate_answer(context, FixtureClient())
    if report["state"] != "draft_ready":
        raise ValueError("Ошибка сборки учебного отчёта D. " + str(report["error"]))
    if name in ("wrong-id", "wrong-quote"):
        # Имитируем испорченный экспорт: E должен сам повторить проверку ссылок.
        broken = deepcopy(answer)
        citation = broken["claims"][0]["citations"][0]
        if name == "wrong-id":
            citation["chunk_id"] = "absent-source"
        else:
            citation["quote"] = "Арендная плата составляет 900 000 рублей в месяц."
        report["draft"] = broken
        report["attempts"][0]["raw_response"] = compact(broken)
    report.update(origin="handwritten_demo", created_at=context["created_at"])
    return report
