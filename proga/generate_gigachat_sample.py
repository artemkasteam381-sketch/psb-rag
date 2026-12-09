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
OUTPUT_FILE = PROJECT_DIR / "generated_questions.json"
OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
OAUTH_SCOPE = "GIGACHAT_API_B2B"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"

GENERATION_PROMPT = """
Ты составляешь примеры для обучения поиску по юридическим и внутренним документам.
Пользователь — юрист, который ищет конкретное положение для рабочей задачи.

На входе список фрагментов с полями chunk_id и text. Первый фрагмент — целевой.
Каждый вопрос должен опираться на него хотя бы частично.

Составь до пяти вопросов. Выбирай только уместные варианты: точный вопрос
о правиле или условии, короткий рабочий запрос, вопрос по конкретной ситуации
или составной вопрос по связанным фрагментам.

Требования:
1. Ответ на каждую часть вопроса должен подтверждаться входными фрагментами.
   Если ответа в них нет, пропусти вопрос.
2. Если два вопроса ищут один и тот же факт и отличаются только словами,
   оставь один. Допустимо вернуть меньше пяти вопросов.
3. Используй естественные формулировки и не подсказывай ответ в вопросе.
4. Если описываешь ситуацию, укажи её существенные обстоятельства. Не придумывай
   правила, сроки, суммы, исключения или полномочия.
5. Для каждой части ответа приведи дословную непрерывную цитату. Сохрани числа,
   условия и исключения. Проверь, кто совершает действие и кого оно касается.
6. Используй только ID из входных данных. У каждого вопроса должен быть
   хотя бы один объект в evidence.

Верни только JSON-массив без Markdown. Формат одного элемента:
{
  "query": "Вопрос пользователя",
  "answer": "Краткий ответ по фрагментам",
  "evidence": [
    {
      "chunk_id": "ID из входных данных",
      "quote": "Дословная цитата",
      "supports": "Какую часть ответа подтверждает цитата"
    }
  ]
}
Если подходящих вопросов нет, верни [].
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


def main():
    settings = dotenv_values(ENV_FILE, interpolate=False, encoding="utf-8-sig")
    key = settings["GIGACHAT_CREDENTIALS"].strip()
    prompt = GENERATION_PROMPT.strip() + "\n\nВходные фрагменты:\n" + json.dumps(
        INPUT_CHUNKS, ensure_ascii=False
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
                "max_tokens": 1200,
            },
        )
        response.raise_for_status()

    content = response.json()["choices"][0]["message"]["content"]
    questions = json.loads(content)
    OUTPUT_FILE.write_text(
        json.dumps(questions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Результат сохранён в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
