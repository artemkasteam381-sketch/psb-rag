"""Блок D: реальная Qwen составляет черновик ответа по окончательному контексту C."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from answer_generator import display_answer, generate_answer, system_message
from answer_schema import strict_json
from runtime import (add_model_arguments, init_d_log, last_d, latest_c, load_http_client,
                     load_pipeline, make_client, save_d_report)


HERE = Path(__file__).resolve().parent
CASES = ["rent", "partial", "insufficient", "ambiguous", "injection", "editions"]


def load_example(name):
    return strict_json((HERE / "examples" / (name + "_context.json")).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-last-c", action="store_true", help="Повторно не запускать B и C")
    mode.add_argument("--context-file", type=Path, help="Полный JSON-отчёт C")
    mode.add_argument("--demo", choices=CASES, help="Готовый учебный C; D вызывает настоящую Qwen")
    mode.add_argument("--question", help="Один вопрос через A → B → C → D")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--manual-file", type=Path)
    backend.add_argument("--retriever", help="Путь к Python-адаптеру поиска: adapter.py:retrieve")
    parser.add_argument("--a-dir", type=Path, default=HERE.parent / "block A")
    parser.add_argument("--b-dir", type=Path, default=HERE.parent / "block B")
    parser.add_argument("--c-dir", type=Path, default=HERE.parent / "block C")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--conversation")
    parser.add_argument("--b-num-ctx", type=int, default=8192)
    parser.add_argument("--b-num-predict", type=int, default=1536)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-fragments", type=int, default=12)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    http = load_http_client(args.b_dir)
    if args.check:
        check = make_client(http, args).check()
        print("Сервер:", check["base_url"])
        print("Установленные модели:", ", ".join(model.get("name", "?") for model in check["models"]))
        print("Выбранная модель:", check["model"], "— найдена" if check["installed"] else "— не найдена")
        return 0 if check["installed"] else 1

    def run_d(context, store=None):
        if not args.json and context.get("state") == "ready":
            print("Генерирую черновик в Qwen:", args.model)
        report = generate_answer(context, make_client(http, args, context))
        report["source_context_file"] = context.get("output_file")
        path = save_d_report(report, HERE, args.output, store)
        display_answer(report, as_json=args.json)
        if not args.json:
            print("Отчёт D:", path)
        return report

    if args.demo or args.context_file:
        if args.demo:
            context = load_example(args.demo)
            if not args.json:
                print("Учебный вход C. Блок D вызывает реальную модель; готовые ответы не подставляются.")
        else:
            context = strict_json(args.context_file.read_text(encoding="utf-8-sig"))
            if not isinstance(context, dict):
                raise ValueError("В --context-file нужен объект отчёта C")
        report = run_d(context)
        return 0 if report["state"] == "draft_ready" else 1

    # Без выбранного поиска удобно продолжить уже выполненный C одной командой.
    if args.question is None and args.manual_file is None and args.retriever is None:
        args.from_last_c = True
    if not args.from_last_c and args.manual_file is None and args.retriever is None:
        parser.error("Для нового вопроса нужен --manual-file либо --retriever")

    c_cli, b_cli, handler, ChatStore = load_pipeline(args.a_dir, args.b_dir, args.c_dir)
    store = ChatStore(args.db or args.a_dir.resolve() / "data" / "chat.sqlite3")
    init_d_log(store)
    if args.from_last_c:
        context = latest_c(store, args.conversation)
        if not args.json:
            print("Использую сохранённый C; B и поиск повторно не вызываются.")
        report = run_d(context, store)
        return 0 if report["state"] in {"draft_ready", "upstream_needs_clarification"} else 1

    b_cli.initialize_run_log(store)
    c_cli.init_log(store)
    b_settings = http.Settings(model=args.model, base_url=args.base_url, timeout=args.timeout, think=args.think,
                               num_ctx=args.b_num_ctx, num_predict=args.b_num_predict)
    d_client = make_client(http, args)
    context_settings = c_cli.ContextSettings(context_window=d_client.settings.num_ctx,
                                            prompt_reserve=len(system_message().encode("utf-8")),
                                            answer_reserve=d_client.settings.num_predict,
                                            top_k=args.top_k, max_fragments=args.max_fragments)

    def backend():
        return c_cli.ManualRetriever(args.manual_file) if args.manual_file is not None else c_cli.FunctionRetriever(args.retriever)

    configured = backend()
    conversation_id = args.conversation or store.create_conversation()
    store.get_context(conversation_id)

    def run_pipeline(prepared, previous_b=None):
        report_b = previous_b
        if report_b is None or report_b["state"] != "ok":
            if not args.json:
                print("Разбор вопроса в B:", args.model)
            report_b = b_cli.analyze_request(prepared, b_settings, contract_search=bool(args.retriever))
            b_cli.save_report(store, report_b)
            if report_b["state"] == "ok" and report_b["analysis"]["status"] == "needs_clarification":
                store.save_assistant_reply(prepared["conversation_id"], prepared["request_id"], report_b["analysis"]["clarifying_question"])
        selected_backend = backend() if args.manual_file is not None else configured
        context = c_cli.prepare_context(prepared, report_b, selected_backend, context_settings)
        c_cli.save_context_report(context, store=store)
        report_d = run_d(context, store)
        return report_b, report_d

    if args.question is not None:
        prepared = handler(store, conversation_id, args.question)
        _, report = run_pipeline(prepared)
        return 0 if report["state"] in {"draft_ready", "upstream_needs_clarification"} else 1

    print("Диалог:", conversation_id)
    print("Вводи вопрос. D показывает черновик с источниками; окончательная публикация появится после E/F.")
    print("В ручном режиме фрагменты заранее подбираются под вопрос.")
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
            report = last_d(store, conversation_id)
            if report is not None:
                display_answer(report, as_json=args.json)
            else:
                print("Черновика D пока нет.")
            continue
        if command == "/retry":
            if pending is None:
                print("Нет запроса для повтора в текущей сессии.")
                continue
            prepared, report_b = pending
        elif not command:
            print("Введите непустой вопрос.")
            continue
        else:
            prepared = handler(store, conversation_id, text)
            report_b = None
        report_b, report = run_pipeline(prepared, report_b)
        pending = None if report["state"] == "upstream_needs_clarification" else (prepared, report_b)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print("Ошибка:", error, file=sys.stderr)
        raise SystemExit(1)
    except (EOFError, KeyboardInterrupt):
        print("\nРабота завершена.")
