"""Блок F. Показать ответ после E либо обработать новый вопрос через A–F."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys

from integration import demo_e, latest_e, load_dependencies, new_d, open_store, original_d, review_d


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def show(report, *, as_json=False):
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    from final_answer import verification_label
    if report["demo"]:
        print("Учебный пример с заранее заданными ответом и рецензией.\n")
    if report.get("question"):
        print("Вопрос", report["question"], "\n")
    print(report["text"])
    if report["state"] == "ready":
        print(verification_label(report))
    elif report["state"] == "clarification":
        print("Блок B запросил уточнение до поиска. Проверка ответа ещё не запускалась.")
    else:
        print("Состояние E", report["e_state"], "• дальнейшее действие", report["next_step"])
        for issue in report["issues"]:
            print("-", issue)
    saved = report["publication"]
    if saved["state"] in ("saved", "already_saved"):
        print("Ответ в истории диалога", report["conversation_id"])
    elif report["state"] == "ready":
        print("История", saved.get("reason", saved["state"]))
    print("Ответ и источники", report["markdown_file"])
    print("Отчёт F", report["output_file"])


def exit_code(report):
    if report["publication"]["state"] in ("error", "conflict"):
        return 1
    if report["state"] in ("ready", "clarification"):
        return 0
    return 2 if report["e_state"] in ("validation_failed", "review_required") else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--e-file", type=Path, help="Полный сохранённый JSON-отчёт E")
    mode.add_argument("--from-last-e", action="store_true", help="Последний E, включая непройденный. Режим по умолчанию")
    mode.add_argument("--from-last-d", action="store_true", help="Сначала выполнить E для последнего D")
    mode.add_argument("--draft-file", type=Path, help="Сначала выполнить E для указанного D")
    mode.add_argument("--question", help="Новый вопрос через A–F")
    mode.add_argument("--demo", choices=("rent", "partial", "insufficient", "ambiguous", "rejected"),
                      help="Оформление учебных ответов без Ollama и записи в историю")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--manual-file", type=Path, help="Ручные фрагменты C для нового вопроса")
    backend.add_argument("--retriever", help="Адаптер поиска C, например adapter.py:retrieve")
    for letter in "abcde":
        parser.add_argument("--" + letter + "-dir", type=Path, default=PROJECT / ("block " + letter.upper()))
    parser.add_argument("--db", type=Path, help="Общая база SQLite A")
    parser.add_argument("--conversation", help="ID диалога")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data", help="Ответы и тексты источников F")
    parser.add_argument("--e-data-dir", type=Path, help="Отчёты и прежний журнал исправлений E")
    parser.add_argument("--no-history", action="store_true", help="Показать ответ и сохранить файлы F")
    parser.add_argument("--source", help="Дополнительно показать полный фрагмент по номеру или chunk ID")
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL"))
    parser.add_argument("--judge-model", help="Модель рецензента E")
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--num-ctx", type=int, help="Окно генератора D при новом вопросе")
    parser.add_argument("--num-predict", type=int, help="Резерв ответа D при новом вопросе")
    parser.add_argument("--b-num-ctx", type=int, help="Окно разбора вопроса B при новом вопросе")
    parser.add_argument("--top-k", type=int, default=5, help="Лимит основных фрагментов одного поискового вызова C")
    parser.add_argument("--max-fragments", type=int, default=12, help="Лимит окончательных фрагментов C с зависимостями")
    parser.add_argument("--judge-num-ctx", type=int)
    parser.add_argument("--judge-num-predict", type=int, default=2048)
    parser.add_argument("--repair-num-ctx", type=int)
    parser.add_argument("--repair", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--semantic", choices=("qwen", "manual"))
    parser.add_argument("--review-file", type=Path, help="Заполненная ручная рецензия E для выбранного D")
    parser.add_argument("--context-file", type=Path, help="Исходный отчёт C для дополнительной сверки E/D")
    parser.add_argument("--guardrails", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    args.e_data_dir = args.e_data_dir or args.e_dir / "data"
    new_input = args.manual_file is not None or args.retriever is not None
    saved_input = args.e_file or args.from_last_e or args.from_last_d or args.draft_file or args.demo
    if new_input and saved_input:
        parser.error("--manual-file и --retriever используются при вводе нового вопроса.")
    if args.question is not None and not new_input:
        parser.error("Для нового вопроса выбери --manual-file или --retriever.")
    if args.review_file and args.semantic == "qwen":
        parser.error("--review-file задаёт ручную смысловую оценку.")
    if args.json and args.source:
        parser.error("Для вывода источника используй --source без --json.")
    if args.json and new_input and args.question is None:
        parser.error("Для --json передай один вопрос через --question.")
    _, http = load_dependencies(args)
    from final_answer import make_final
    from publication import last_final, save_final, show_source
    from report_io import latest_d, read_object

    def finish(report_e, origin, draft=None, store=None, demo=False):
        context_path = args.context_file
        if context_path is None and draft and draft.get("source_context_file"):
            saved_c = Path(draft["source_context_file"])
            if saved_c.is_file():
                context_path = saved_c
        context = read_object(context_path) if context_path else None
        final = make_final(report_e, draft=draft, original_c=context, origin=origin, demo=demo)
        save_final(final, args.data_dir, store, history=not args.no_history and not demo)
        show(final, as_json=args.json)
        if args.source:
            show_source(final, args.source)
        return final

    def ask(question, store, conversation):
        args.question, args.conversation = question, conversation
        if not args.json:
            print("Выполняются разбор вопроса, генерация и проверка ответа…", flush=True)
        draft, origin = new_d(question, args)
        report_e, e_path = review_d(draft, args, http, origin)
        return finish(report_e, e_path, draft, store)

    if new_input:
        # Проверка ручного файла/адаптера выполняется до сохранения вопроса.
        from runtime import load_pipeline
        c_cli, _, _, _ = load_pipeline(args.a_dir, args.b_dir, args.c_dir)
        if args.manual_file:
            c_cli.ManualRetriever(args.manual_file)
        store = open_store(args, create=True)
        conversation = args.conversation or store.create_conversation()
        store.get_context(conversation)
        if args.question is not None:
            return exit_code(ask(args.question, store, conversation))
        print("Диалог", conversation)
        print("Введи вопрос. Команды /new, /list, /use ID, /history, /last, /source НОМЕР, /exit")
        last = None
        while True:
            text = input("\nВопрос или команда: ").strip()
            if text == "/exit":
                return 0
            if text == "/new":
                conversation, last = store.create_conversation(), None
                print("Новый диалог", conversation)
            elif text == "/list":
                print(json.dumps(store.list_conversations(), ensure_ascii=False, indent=2))
            elif text == "/history":
                print(json.dumps(store.get_history(conversation), ensure_ascii=False, indent=2))
            elif text.startswith("/use "):
                candidate = text.split(maxsplit=1)[1]
                try:
                    store.get_context(candidate)
                    conversation, last = candidate, None
                    print("Выбран диалог", conversation)
                except ValueError as exc:
                    print(exc)
            elif text == "/last":
                last = last or last_final(store, conversation)
                if last:
                    show(last)
                else:
                    print("В этом диалоге ещё нет ответа F.")
            elif text.startswith("/source "):
                last = last or last_final(store, conversation)
                try:
                    if last is None:
                        raise ValueError("Сначала задай вопрос или выбери ответ через /last.")
                    show_source(last, text.split(maxsplit=1)[1])
                except ValueError as exc:
                    print(exc)
            elif text.startswith("/"):
                print("Неизвестная команда.")
            elif text:
                try:
                    last = ask(text, store, conversation)
                except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                    last = None
                    print("Не удалось завершить запрос.", exc)
            else:
                print("Введите непустой вопрос.")

    if args.demo:
        report_e, draft = demo_e(args.demo, args, http)
        return exit_code(finish(report_e, "demo/" + args.demo, draft, demo=True))
    if args.from_last_d or args.draft_file:
        if args.draft_file:
            draft, origin = read_object(args.draft_file), str(args.draft_file.resolve())
        else:
            draft, origin = latest_d(args.db or args.a_dir / "data" / "chat.sqlite3", args.d_dir / "data" / "drafts",
                                     args.conversation, db_only=args.db is not None)
        report_e, e_path = review_d(draft, args, http, origin)
    else:
        report_e, e_path = (read_object(args.e_file), str(args.e_file.resolve())) if args.e_file else latest_e(args)
        draft = original_d(report_e, args) if report_e.get("state") == "passed" else None
    if args.conversation and report_e.get("conversation_id") != args.conversation:
        parser.error("Выбранный отчёт относится к другому диалогу. Проверь --conversation и путь к файлу.")
    store = open_store(args) if not args.no_history else None
    return exit_code(finish(report_e, e_path, draft, store))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print("Ошибка", exc, file=sys.stderr)
        raise SystemExit(1)
    except (EOFError, KeyboardInterrupt):
        print("\nРабота завершена.", file=sys.stderr)
        raise SystemExit(130)
