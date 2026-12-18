"""Учебный CLI блока A. Запуск: python app.py. Qwen пока не вызывается."""

import argparse
import json
from pathlib import Path

from input_handler import handle_user_message
from storage import ChatStore


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(Path(__file__).parent / 'data' / 'chat.sqlite3'))
    parser.add_argument("--conversation", help="ID ранее созданного диалога")
    parser.add_argument("--debug", action="store_true", help="Показывать подготовленный запрос целиком")
    args = parser.parse_args()
    store = ChatStore(args.db)
    conversation_id = args.conversation or store.create_conversation()
    store.get_context(conversation_id)  # Проверяем ID до начала ввода.
    print("Диалог:", conversation_id)
    print("Один диалог — одна задача. Для другой задачи используй /new.")
    print("Команды: /new, /list, /use ID, /history, /context, /exit")
    print("Введи вопрос обычным текстом. Дополнительные поля заполнять не нужно.")
    print("Пока подключено только сохранение диалога; поиск и LLM ещё не подключены.")
    while True:
        text = input("\nВопрос или команда: ")
        if text.strip() == '/exit':
            return
        if text.strip() == '/new':
            conversation_id = store.create_conversation()
            print("Новый диалог:", conversation_id)
            continue
        if text.strip() == '/list':
            show(store.list_conversations())
            continue
        if text.strip().startswith('/use '):
            candidate = text.strip().split(maxsplit=1)[1]
            try:
                store.get_context(candidate)
            except ValueError as error:
                print(error)
            else:
                conversation_id = candidate
                print("Выбран диалог:", conversation_id)
            continue
        if text.strip() == '/history':
            show(store.get_history(conversation_id))
            continue
        if text.strip() == '/context':
            show(store.get_context(conversation_id))
            continue
        if not text.strip():
            print("Введите непустой вопрос.")
            continue

        try:
            request = handle_user_message(store, conversation_id, text)
        except ValueError as error:
            print(error)
            continue
        if args.debug:
            show(request)
        else:
            print("Вопрос сохранён.")


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nРабота завершена. Диалоги сохранены.")
    except ValueError as error:
        raise SystemExit(str(error))
