"""Блок C: ручные фрагменты сейчас, функция поиска позднее. Папки A/B/C рядом."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from uuid import uuid4

from context_builder import ContextSettings, display_context, prepare_context
from retrievers import FunctionRetriever, ManualRetriever, RetrievalError


HERE = Path(__file__).resolve().parent


def load_block_b(directory):
    directory = Path(directory).resolve()
    path = directory / "app.py"
    if not path.is_file():
        raise ValueError(f"Нет {path}. Положи block C рядом с block B либо укажи --b-dir")
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("_rag_block_b_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("question_analyzer", "analysis_schema", "ollama_client"):
        imported = sys.modules.get(name)
        if imported is None or Path(imported.__file__).resolve().parent != directory:
            raise ValueError("Импортирован другой модуль B. Запусти app.py отдельным процессом")
    return module


def init_log(store):
    with store.connection() as connection:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS block_c_runs (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
                source_message_id TEXT NOT NULL REFERENCES messages(id), request_id TEXT NOT NULL,
                state TEXT NOT NULL, report_json TEXT NOT NULL
            )""")


def save_context_report(report, output=None, store=None):
    path = Path(output) if output else HERE / "data" / "contexts" / (str(report["request_id"]) + "_" + uuid4().hex[:8] + ".json")
    report["output_file"] = str(path.resolve())
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if store is not None:
        with store.connection() as connection:
            with connection:
                connection.execute("INSERT INTO block_c_runs VALUES (?, ?, ?, ?, ?, ?)",
                                   (str(uuid4()), report["conversation_id"], report["source_message_id"],
                                    report["request_id"], report["state"], encoded))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")
    return path


def load_latest_b(store, conversation_id=None):
    with store.connection() as connection:
        where, parameters = (" WHERE conversation_id = ?", (conversation_id,)) if conversation_id else ("", ())
        row = connection.execute("SELECT report_json FROM block_b_runs" + where + " ORDER BY rowid DESC LIMIT 1", parameters).fetchone()
    if row is None:
        raise ValueError("В базе ещё нет отчёта B. Запусти B либо передай --question для цепочки A → B → C")
    report = json.loads(row["report_json"])
    messages = report["input"]["messages"]
    if not messages or messages[-1]["id"] != report["source_message_id"]:
        raise ValueError("Нарушена связь последнего отчёта B с исходным вопросом")
    current = dict(messages[-1], request_id=report["request_id"])
    prepared = {"request_id": report["request_id"], "conversation_id": report["conversation_id"],
                "current_message": current, "history": messages[:-1],
                "explicit_context": report["input"].get("explicit_context", {})}
    return prepared, report


def demo_request(name):
    questions = {
        "rent": "Какова ежемесячная арендная плата по договору А-08/2024 и до какого числа её вносят?",
        "editions": "Чем различаются правила согласования договоров в редакциях 2023 и 2025 годов?",
    }
    question = questions[name]
    prepared = {"request_id": "demo-" + name, "conversation_id": "demo", "current_message": {
        "id": "demo-user", "request_id": "demo-" + name, "role": "user", "content": question}, "history": []}
    report = {"request_id": prepared["request_id"], "conversation_id": "demo", "source_message_id": "demo-user",
              "state": "ok", "origin": "manual_fixture_not_qwen", "analysis": {
                  "status": "ready_for_retrieval", "standalone_question": question,
                  "search_queries": [question], "facts": [], "missing_information": []}}
    return prepared, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", choices=["rent", "editions"], help="Проверка C без вызова Qwen, с явно учебным входом B")
    mode.add_argument("--from-last-b", action="store_true", help="Взять последний отчёт B из базы без повторного вызова модели")
    mode.add_argument("--question", help="Один вопрос через A → реальную Qwen в B → C")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--manual-file", type=Path)
    backend.add_argument("--retriever", help="Путь к адаптеру и имя функции: adapter.py:retrieve")
    parser.add_argument("--a-dir", type=Path, default=HERE.parent / "block A")
    parser.add_argument("--b-dir", type=Path, default=HERE.parent / "block B")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--conversation")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--num-ctx", type=int, default=8192, help="Окно B; также окно C, если --context-window не задан")
    parser.add_argument("--num-predict", type=int, default=1536, help="Лимит ответа B")
    parser.add_argument("--think", choices=["off", "on", "default"], default="off")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--prompt-reserve", type=int, default=1024)
    parser.add_argument("--answer-reserve", type=int, default=1024)
    parser.add_argument("--max-fragments", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    context_settings = ContextSettings(context_window=args.context_window or args.num_ctx,
                                       prompt_reserve=args.prompt_reserve, answer_reserve=args.answer_reserve,
                                       max_fragments=args.max_fragments, top_k=args.top_k)
    if args.demo and args.manual_file is None and args.retriever is None:
        args.manual_file = HERE / "examples" / (args.demo + "_retrieval.json")
    if args.manual_file is None and args.retriever is None:
        parser.error("На этом этапе выбери --manual-file с готовыми фрагментами либо --demo rent")

    def get_backend():
        return ManualRetriever(args.manual_file) if args.manual_file is not None else FunctionRetriever(args.retriever)

    configured_backend = get_backend()  # Проверяем до записи пользовательского вопроса.

    def run_c(prepared, b_report, store=None):
        # Ручной файл перечитывается при /retry. Python-адаптер загружается один
        # раз: его инициализация может включать подключение к индексу поиска.
        backend = get_backend() if args.manual_file is not None else configured_backend
        report = prepare_context(prepared, b_report, backend, context_settings)
        path = save_context_report(report, args.output, store)
        display_context(report, as_json=args.json)
        if not args.json:
            print("\nОтчёт:", path)
        return report

    if args.demo:
        if not args.json:
            print("Демонстрация C: вход B и выбор фрагментов заданы вручную; Qwen не вызывается.")
        report = run_c(*demo_request(args.demo))
        return 0 if report["state"] == "ready" else 1

    b_cli = load_block_b(args.b_dir)
    client_module = sys.modules["ollama_client"]
    # Сохраняем имена модели и сервера из настроек B, если они не переопределены.
    import os
    settings = client_module.Settings(model=args.model or os.environ.get("QWEN_MODEL", "qwen3.5:4b"),
                                      base_url=args.base_url or os.environ.get("QWEN_BASE_URL", "http://localhost:11434"),
                                      timeout=args.timeout, num_ctx=args.num_ctx, num_predict=args.num_predict, think=args.think)
    handler, ChatStore = b_cli.load_block_a(args.a_dir)
    store = ChatStore(args.db or args.a_dir.resolve() / "data" / "chat.sqlite3")
    b_cli.initialize_run_log(store)
    init_log(store)
    if args.from_last_b:
        prepared, b_report = load_latest_b(store, args.conversation)
        if not args.json:
            print("Использую последний B; модель повторно не вызывается. Диалог:", prepared["conversation_id"])
        report = run_c(prepared, b_report, store)
        return 0 if report["state"] in {"ready", "needs_clarification"} else 1

    conversation_id = args.conversation or store.create_conversation()
    store.get_context(conversation_id)

    def run_b(prepared):
        if not args.json:
            print("Разбор вопроса в Qwen:", settings.model)
        b_report = b_cli.analyze_request(prepared, settings, contract_search=bool(args.retriever))
        b_cli.save_report(store, b_report)
        if b_report["state"] == "ok" and b_report["analysis"]["status"] == "needs_clarification":
            store.save_assistant_reply(prepared["conversation_id"], prepared["request_id"], b_report["analysis"]["clarifying_question"])
        return b_report

    if args.question is not None:
        prepared = handler(store, conversation_id, args.question)
        report = run_c(prepared, run_b(prepared), store)
        return 0 if report["state"] in {"ready", "needs_clarification"} else 1
    print("Диалог:", conversation_id)
    print("Вводи вопрос. Сейчас подключены A, B и подготовка контекста C.")
    print("Ручной файл не ищет по базе автоматически: для каждого вопроса заранее выбери подходящие фрагменты.")
    print("Команды: /new, /list, /use ID, /history, /last, /retry, /exit")
    pending = None
    while True:
        text = input("\nВопрос или команда: ")
        command = text.strip()
        if command == "/exit":
            return 0
        if command == "/new":
            conversation_id, pending = store.create_conversation(), None
            print("Новый диалог:", conversation_id)
            continue
        if command in {"/list", "/history"}:
            value = store.list_conversations() if command == "/list" else store.get_history(conversation_id)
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
            with store.connection() as connection:
                row = connection.execute("SELECT report_json FROM block_c_runs WHERE conversation_id = ? ORDER BY rowid DESC LIMIT 1", (conversation_id,)).fetchone()
            if row:
                display_context(json.loads(row["report_json"]), as_json=args.json)
            else:
                print("Отчёта C пока нет.")
            continue
        if command == "/retry":
            if pending is None:
                print("Нет запроса для повторной подготовки контекста в этой сессии.")
                continue
            prepared, b_report = pending
            if b_report["state"] != "ok":
                b_report = run_b(prepared)
        elif not command:
            print("Введите непустой вопрос.")
            continue
        else:
            prepared = handler(store, conversation_id, text)
            b_report = run_b(prepared)
        report = run_c(prepared, b_report, store)
        pending = None if report["state"] == "needs_clarification" else (prepared, b_report)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print("Ошибка:", error, file=sys.stderr)
        raise SystemExit(1)
    except (EOFError, KeyboardInterrupt):
        print("\nРабота завершена.")
