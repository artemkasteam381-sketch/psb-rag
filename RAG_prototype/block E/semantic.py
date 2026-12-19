"""Единый формат смысловой рецензии для Qwen и человека."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

from answer_generator import compact
from answer_schema import array_schema, object_schema, strict_json, text_schema
from evidence import digest


CLAIM_VERDICTS = ("supported", "contradicted", "unsupported", "uncertain")
GLOBAL_VERDICTS = ("pass", "fail", "uncertain")
EVIDENCE = array_schema(object_schema({"chunk_id": text_schema(300), "quote": text_schema(2500)}), 6)


def check_schema(labels, claim=False):
    fields = {"index": {"type": "integer", "minimum": 1, "maximum": 12}} if claim else {}
    fields.update(verdict={"type": "string", "enum": list(labels)}, reason=text_schema(600), evidence=EVIDENCE)
    return object_schema(fields)


REVIEW_SCHEMA = object_schema({
    "claim_checks": array_schema(check_schema(CLAIM_VERDICTS, claim=True), 12),
    "coverage": check_schema(GLOBAL_VERDICTS), "status": check_schema(GLOBAL_VERDICTS),
})
PROMPT = Path(__file__).with_name("reviewer_prompt.txt")


def candidate_key(payload, answer):
    return digest(compact({"context": payload, "draft": answer}))


def review_form(payload, answer):
    def undecided():
        return {"verdict": "uncertain", "reason": "Требуется проверка.", "evidence": []}
    return {"candidate_sha256": candidate_key(payload, answer), "review": {
        "claim_checks": [dict(undecided(), index=i) for i in range(1, 1 + len(answer["claims"]))],
        "coverage": undecided(), "status": undecided()}}


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def validate_review(review, answer, chunks):
    expect(isinstance(review, dict) and set(review) == set(REVIEW_SCHEMA["required"]),
           "Рецензии нужны поля claim_checks, coverage и status.")
    claims, rows = answer["claims"], review["claim_checks"]
    expect(isinstance(rows, list), "Поле claim_checks должно быть списком.")
    expect(len(rows) == len(claims),
           f"Число проверок E не совпало с числом выводов D. Ожидалось {len(claims)}, получено {len(rows)}.")
    source = {ch["id"]: ch["text"] for ch in chunks}
    seen = set()

    def check(row, claim_level):
        keys = {"verdict", "reason", "evidence"}
        if claim_level:
            keys.add("index")
        expect(isinstance(row, dict) and set(row) == keys, "У решения рецензента неверные поля.")
        verdict = row["verdict"]
        expect(verdict in (CLAIM_VERDICTS if claim_level else GLOBAL_VERDICTS), "Неизвестный вердикт рецензента.")
        expect(isinstance(row["reason"], str) and row["reason"].strip() and len(row["reason"]) <= 600,
               "Рецензент должен кратко обосновать вердикт.")
        citations = row["evidence"]
        expect(isinstance(citations, list) and len(citations) <= 6, "Неверный список ссылок рецензента.")
        if claim_level:
            index = row["index"]
            expect(type(index) is int and 1 <= index <= len(claims) and index not in seen,
                   "Пропущен или повторён номер вывода.")
            seen.add(index)
            if verdict in ("supported", "contradicted"):
                expect(bool(citations), "Для поддержки или противоречия нужна дословная цитата.")
        for citation in citations:
            expect(isinstance(citation, dict) and set(citation) == {"chunk_id", "quote"}, "Неверная ссылка рецензента.")
            chunk_id, quote = citation["chunk_id"], citation["quote"]
            expect(isinstance(chunk_id, str) and chunk_id in source and len(chunk_id) <= 300 and
                   isinstance(quote, str) and quote.strip() and len(quote) <= 2500 and quote in source[chunk_id],
                   "Рецензент указал неизвестный источник или недословную цитату.")
            if claim_level and verdict == "supported":
                expect(any(c["chunk_id"] == chunk_id and quote in c["quote"] for c in claims[index - 1]["citations"]),
                       "Поддержка должна опираться на цитату самого вывода.")

    for row in rows:
        check(row, True)
    for section in ("coverage", "status"):
        check(review[section], False)
    return review


def decision(review):
    failures, uncertain = [], []
    results = [(f"Вывод {row['index']}", row) for row in review["claim_checks"]]
    results.extend([("Полнота", review["coverage"]), ("Статус", review["status"])])
    for label, row in results:
        if row["verdict"] in ("contradicted", "unsupported", "fail"):
            failures.append(label + ". " + row["reason"])
        elif row["verdict"] == "uncertain":
            uncertain.append(label + ". " + row["reason"])
    if failures:
        return "fail", failures + uncertain
    return ("uncertain", uncertain) if uncertain else ("pass", [])


def evidence_refs(answer, chunks):
    """Ссылки привязаны к порядку проверяемых claims и неизменённых фрагментов C."""
    refs = {f"C{i}.{j}": c for i, claim in enumerate(answer["claims"], 1)
            for j, c in enumerate(claim["citations"], 1)}
    # Для опровержения доступен любой переданный источник. Не обрезаем текст.
    for i, source in enumerate(chunks, 1):
        text = source["text"]
        if len(text) <= 2500:
            refs[f"S{i}"] = dict(chunk_id=source["id"], quote=text)
        else:
            for j, start in enumerate(range(0, len(text), 2500), 1):
                refs[f"S{i}.{j}"] = dict(chunk_id=source["id"], quote=text[start:start+2500])
    return refs


def read_review(record, answer, chunks):
    """Воспроизводимо раскрываем выбор рецензента в E и при повторной проверке в F."""
    review = strict_json(record["raw_response"])
    if record.get("evidence_format") != "refs-v1":
        return review
    refs = evidence_refs(answer, chunks)
    expect(isinstance(review, dict) and isinstance(review.get("claim_checks"), list),
           "Неверный формат рецензии.")
    for row in [*review["claim_checks"], review.get("coverage"), review.get("status")]:
        expect(isinstance(row, dict) and isinstance(row.get("evidence"), list), "Неверные ссылки рецензента.")
        evidence = []
        for ref in row["evidence"]:
            # Старый клиент может прислать полную ссылку. Она по-прежнему проходит validate_review.
            if isinstance(ref, dict):
                evidence.append(ref)
                continue
            expect(isinstance(ref, str) and ref in refs, "Рецензент указал неизвестную метку источника.")
            if row.get("verdict") == "supported":
                expect(ref.startswith(f"C{row.get('index')}."), "Метка не относится к проверяемому выводу.")
            evidence.append(dict(refs[ref]))
        row["evidence"] = evidence
    return review


def ask_reviewer(payload, answer, client, record):
    # При отсутствии утверждений проверяем обоснованность отказа и полноту,
    # без вымышленных проверок. Каждый запрос получает собственную схему.
    count = len(answer["claims"])
    schema = deepcopy(REVIEW_SCHEMA)
    rows = schema["properties"]["claim_checks"]
    rows.update(minItems=count, maxItems=count)
    if count:
        rows["items"]["properties"]["index"]["maximum"] = count
        instruction = f"Return exactly {count} claim_checks, numbered 1 through {count}."
    else:
        rows["const"] = []
        instruction = "Return claim_checks=[] exactly. Still evaluate coverage and status."
    refs = evidence_refs(answer, payload["source_fragments"])
    pointer = array_schema({"type": "string", "enum": list(refs)}, 6) if refs else array_schema({}, 0)
    for field in (rows["items"], schema["properties"]["coverage"], schema["properties"]["status"]):
        field["properties"]["evidence"] = pointer
    record["evidence_format"] = "refs-v1"
    record["expected_claim_checks"] = count
    system = PROMPT.read_text(encoding="utf-8") + "\n" + instruction + "\nOUTPUT_SCHEMA\n" + compact(schema)
    user = compact({"context": payload, "draft": answer})
    settings = client.settings
    total = len(system.encode()) + len(user.encode()) + settings.num_predict + 128
    record.update(model=settings.model, prompt_sha256=digest(system), input_sha256=digest(user),
                  budget={"method": "utf8_byte_bound", "total_bound": total, "context_window": settings.num_ctx,
                          "answer_reserve": settings.num_predict})
    if total > settings.num_ctx:
        raise ValueError(f"Запрос рецензенту занимает по оценке {total} при окне {settings.num_ctx}. Увеличь --judge-num-ctx.")
    started = perf_counter()
    try:
        result = client.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], schema)
    finally:
        record["elapsed_seconds"] = round(perf_counter() - started, 4)
    record["metrics"] = {k: result[k] for k in ("model", "done_reason", "prompt_eval_count", "eval_count", "total_duration") if k in result}
    record["raw_response"] = result["message"]["content"]
    return read_review(record, answer, payload["source_fragments"])
