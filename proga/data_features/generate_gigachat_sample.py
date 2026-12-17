"""Генерирует вопросы по фрагменту и сохраняет их в JSON."""

import json
import ssl
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import dotenv_values


PROJECT_DIR = Path(r"C:\My_projects\psb")
CERTIFICATE = PROJECT_DIR / "russian_trusted_root_ca_pem.crt"
ENV_FILE = PROJECT_DIR / ".env"
OUTPUT_FILE = PROJECT_DIR / "parsed" / "questions_v2.jsonl"
OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
OAUTH_SCOPE = "GIGACHAT_API_B2B"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"

GENERATION_PROMPT = """
Ты помогаешь создавать обучающий датасет для системы семантического
поиска по юридическим документам, договорам, законодательству
и внутренним регламентам компании.

Твоя задача — придумать реалистичные поисковые запросы, которые
мог бы задать корпоративный юрист, бухгалтер или сотрудник компании
юридическому ассистенту в процессе работы.

На входе тебе предоставлены:

reference — название документа, раздела или статьи, необходимое
для понимания общего контекста.

text — целевой фрагмент документа, который должен быть найден
по сгенерированным запросам.

Сгенерируй 5 разнообразных вопросов к целевому фрагменту.
Если фрагмент содержит много самостоятельных положений,
можешь сгенерировать до 8 вопросов.

Используй разнообразные способы формулировки:

- Прямые вопросы о содержании документа.
- Короткие поисковые запросы без полного предложения.
- Практические рабочие ситуации с конкретными обстоятельствами.
- Вопросы о применимости правила в определённой ситуации.
- Вопросы о правах, обязанностях, ответственности и ограничениях.
- Вопросы о сроках, суммах, исключениях и порядке действий.
- Вопросы с ошибочной предпосылкой, которую позволяет исправить
  содержание документа.
- Составные вопросы, на которые фрагмент отвечает полностью
  или частично.

Старайся моделировать поведение реальных пользователей:

- Используй как профессиональную юридическую лексику, так и
  обычную разговорную речь.
- Варьируй длину и сложность запросов.
- Используй синонимы, сокращения и естественные перефразирования.
- Иногда допускай небольшие опечатки и несовершенную пунктуацию.
- Некоторые пользователи могут не знать точного названия документа
  или юридического термина.
- Используй информацию из reference для конкретизации ситуации,
  когда это уместно.
- Не упоминай номер статьи, пункта или название документа
  в каждом вопросе.
- Не ограничивайся повторением формулировок исходного текста.

Особенно ценны вопросы, которые требуют понимания смысла положения,
даже если в них практически отсутствуют дословные совпадения
с исходным текстом.

Допускается придумывать реалистичные обстоятельства,
суммы, даты и действия участников ситуации.

Главное требование — целевой фрагмент должен содержать информацию,
действительно полезную для ответа на каждый созданный вопрос.
Допускается частичная релевантность, если фрагмент помогает
ответить на конкретную часть составного вопроса.

Не придумывай содержание юридических норм и положений договора.

Если фрагмент короткий, всё равно постарайся придумать несколько
разнообразных запросов. Избегай бессмысленных повторов.

Если перед тобой исключительно заголовок или техническая пометка,
не содержащая полезной информации, верни пустой массив.

Верни исключительно один JSON-массив строк.
Не добавляй ответы, объяснения, цитаты, идентификаторы и Markdown.
Пример формата:

[
    "Первый вопрос",
    "Второй вопрос",
    "Третий вопрос",
    "Четвёртый вопрос",
    "Пятый вопрос"
]

"""

INPUT_CHUNKS = [
    {
        "chunk_id": "test:1",
        "text": (
            "3.1. Арендная плата составляет 450 000 (четыреста пятьдесят тысяч) "
            "рублей в месяц, включая НДС.\n\n"
            "3.2. Арендная плата вносится ежемесячно, не позднее 5-го числа "
            "текущего месяца.\n\n"
            "3.3. Коммунальные платежи и электроэнергия оплачиваются Арендатором "
            "отдельно по счетам Арендодателя на основании показаний приборов учёта.\n\n"
            "3.4. Арендодатель вправе не чаще одного раза в год увеличить размер "
            "арендной платы не более чем на 7%, письменно уведомив Арендатора.\n\n"
            "3.5. При подписании договора Арендатор вносит обеспечительный "
            "платёж в размере месячной арендной платы."
        ),
    }
]


def vopros_create(point):
    settings = dotenv_values(ENV_FILE, interpolate=False, encoding="utf-8-sig")
    key = settings["GIGACHAT_CREDENTIALS"].strip()
    input_chunk = {"reference": point["reference"],
        "text": point["text"]}
    prompt = GENERATION_PROMPT.strip() + "\n\nВходные фрагменты:\n" + json.dumps(
        input_chunk, ensure_ascii=False
    )
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=str(CERTIFICATE))

    with httpx.Client(verify=context, timeout=60.0) as client:
        auth = client.post(
            OAUTH_URL,
            headers={
                "Authorization": f"Basic {key}",
                "RqUID": str(uuid4()),
                "Accept": "application/json",
            },
            data={"scope": OAUTH_SCOPE},
        )
        auth.raise_for_status()
        token = auth.json()["access_token"]

        response = client.post(
            CHAT_URL,
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": "GigaChat-3-Pro",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 10000,
            },
        )
        response.raise_for_status()

        content = response.json()["choices"][0]["message"]["content"]

    try:
        questions = json.loads(content)

    except json.JSONDecodeError as error:
        print(f"Пропускаю пункт {point['point_id']}: {error}")
        print("Ответ GigaChat:", repr(content[:500]))
        return

    if not isinstance(questions, list):
        print(f"Пропускаю пункт {point['point_id']}: ожидался JSON-массив")
        return

    if not questions:
        print(f"Модель вернула пустой массив для {point['point_id']}")
        return

    saved = 0

    with OUTPUT_FILE.open("a", encoding="utf-8") as file:

        for question in questions:

            if not isinstance(question, str) or not question.strip():
                continue

            example = {
                "query": question.strip(),
                "point_id": point["point_id"]
            }

            file.write(json.dumps(example, ensure_ascii=False) + "\n")

            saved += 1

    print(f"Сохранено вопросов: {saved}")


path = PROJECT_DIR / "parsed" / "generation_points.jsonl"

from time import perf_counter

with open(path, encoding="utf-8-sig") as file:
    points = [json.loads(line) for line in file if line.strip()]


total = len(points)
started = perf_counter()

for i, point in enumerate(points, start=1):
    print(f"[{i}/{total}] Отправляю запрос в GigaChat…", flush=True)

    request_started = perf_counter()
    try:
        vopros_create(point)
    except httpx.HTTPError as error:
        print(f"Ошибка API для {point['point_id']}: {error}")
    now = perf_counter()
    request_seconds = now - request_started
    average_seconds = (now - started) / i
    remaining_minutes = average_seconds * (total - i) / 60

    print(
        f"[{i}/{total}] Запрос занял {request_seconds:.1f} с. "
        f"Осталось примерно {remaining_minutes:.1f} мин.",
        flush=True,
    )