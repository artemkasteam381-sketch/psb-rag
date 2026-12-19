"""Блок B с Qwen через Ollama. Папки block A и block B лежат рядом."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from ollama_client import OllamaClient, OllamaError, add_model_arguments, settings_from_args
from question_analyzer import analyze_request, display_report


def load_block_a(directory):
    directory = Path(directory).resolve()
    for filename in ("input_handler.py", "storage.py", "models.py"):
        if not (directory / filename).is_file():
            raise ValueError(f"Нет {directory / filename}. Положи block B рядом с block A либо укажи --a-dir.")
    sys.path.insert(0, str(directory))
    handler = importlib.import_module("input_handler")
    storage = importlib.import_module("storage")
    # Не допускаем незаметного импорта одноимённого модуля из другой папки.
    for module in (handler, storage, importlib.import_module("models")):
        if Path(module.__file__).resolve().parent != directory:
            raise ValueError("Импортирован другой модуль блока A. Запусти app.py отдельным процессом.")
    return handler.handle_user_message, storage.ChatStore


def initialize_run_log(store):
    with store.connection() as connection:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS block_b_runs (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                source_message_id TEXT NOT NULL REFERENCES messages(id),
                request_id TEXT NOT NULL,
                state TEXT NOT NULL,
                report_json TEXT NOT NULL
            )""")


def save_report(store, report):
    with store.connection() as connection:
        with connection:
            connection.execute(
                "INSERT INTO block_b_runs VALUES (?, ?, ?, ?, ?, ?)",
                (str(uuid4()), report["conversation_id"], report["source_message_id"],
                 report["request_id"], report["state"], json.dumps(report, ensure_ascii=False)),
            )


def last_report(store, conversation_id):
    with store.connection() as connection:
        row = connection.execute(
            "SELECT report_json FROM block_b_runs WHERE conversation_id = ? ORDER BY rowid DESC LIMIT 1",
            (conversation_id,),
        ).fetchone()
    return json.loads(row["report_json"]) if row else None


def process_prepared(store, prepared, settings, *, as_json=False):
    if not as_json:
        print(f"Отправляю вопрос в Qwen ({settings.model})...")
    report = analyze_request(prepared, settings)
    save_report(store, report)
    if report["state"] == "ok" and report["analysis"]["status"] == "needs_clarification":
        # Опубликованный уточняющий вопрос — полноценная реплика ассистента.
        # Технический JSON и черновики в messages не записываем.
        store.save_assistant_reply(prepared["conversation_id"], prepared["request_id"],
                                   report["analysis"]["clarifying_question"])
    display_report(report, as_json=as_json)
    if report["state"] != "ok" and not as_json:
        print("Исходный вопрос сохранён. /retry повторит разбор без дублирования реплики.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--a-dir", type=Path, default=Path(__file__).resolve().parent.parent / "block A")
    parser.add_argument("--db", type=Path, help="По умолчанию база блока A: block A/data/chat.sqlite3")
    parser.add_argument("--conversation", help="Открыть существующий диалог")
    parser.add_argument("--question", help="Один вопрос вместо интерактивного режима")
    parser.add_argument("--check", action="store_true", help="Проверить сервер и наличие модели без генерации")
    parser.add_argument("--json", action="store_true", help="Показать полный диагностический отчёт")
    args = parser.parse_args()
    settings = settings_from_args(args)
    if args.check:
        check = OllamaClient(settings).check()
        print("Сервер доступен:", check["base_url"])
        print("Установленные модели:", ", ".join(model.get("name", "?") for model in check["models"]) or "нет")
        if not check["installed"]:
            print(f"Модель {settings.model} не найдена. Выбери установленное имя через --model.")
            return 1
        print("Выбранная модель найдена:", settings.model)
        return 0

    handle_user_message, ChatStore = load_block_a(args.a_dir)
    store = ChatStore(args.db or (args.a_dir.resolve() / "data" / "chat.sqlite3"))
    initialize_run_log(store)
    conversation_id = args.conversation or store.create_conversation()
    store.get_context(conversation_id)
    if args.question is not None:
        prepared = handle_user_message(store, conversation_id, args.question)
        report = process_prepared(store, prepared, settings, as_json=args.json)
        if not args.json:
            print("Диалог:", conversation_id)
        return 0 if report["state"] == "ok" else 1

    print("Диалог:", conversation_id)
    print("Вводи только вопрос. Сейчас проверяется блок B; поиск и юридический ответ ещё не подключены.")
    print("Команды: /new, /list, /use ID, /history, /context, /last, /retry, /exit")
    pending = None
    while True:
        text = input("\nВопрос или команда: ")
        command = text.strip()
        if command == "/exit":
            return 0
        if command == "/new":
            conversation_id = store.create_conversation()
            pending = None
            print("Новый диалог:", conversation_id)
            continue
        if command in {"/list", "/history", "/context"}:
            value = (store.list_conversations() if command == "/list" else
                     store.get_history(conversation_id) if command == "/history" else store.get_context(conversation_id))
            print(json.dumps(value, ensure_ascii=False, indent=2))
            continue
        if command.startswith("/use "):
            candidate = command.split(maxsplit=1)[1]
            try:
                store.get_context(candidate)
            except ValueError as error:
                print(error)
            else:
                conversation_id, pending = candidate, None
                print("Выбран диалог:", conversation_id)
            continue
        if command == "/last":
            report = last_report(store, conversation_id)
            if report is None:
                print("Для этого диалога ещё нет разбора блока B.")
            else:
                display_report(report, as_json=args.json)
            continue
        if command == "/retry":
            if pending is None:
                print("Нет неудавшегося запроса для повтора в текущей сессии.")
                continue
            prepared = pending
        elif not command:
            print("Введите непустой вопрос.")
            continue
        else:
            prepared = handle_user_message(store, conversation_id, text)
        report = process_prepared(store, prepared, settings, as_json=args.json)
        pending = prepared if report["state"] != "ok" else None


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        print("\nРабота завершена. Диалоги сохранены.")
    except (ValueError, OllamaError) as error:
        print("Ошибка:", error, file=sys.stderr)
        raise SystemExit(1)
