"""Проверить черновик D или провести один вопрос через A → B → C → D → E."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import uuid4


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


def load_blocks(b_dir, d_dir):
    for path, module in ((d_dir, "answer_schema"), (d_dir, "answer_generator"), (b_dir, "ollama_client")):
        directory = Path(path).resolve()
        if not (directory / (module + ".py")).is_file():
            raise ValueError(f"Не найден {module}.py в {directory}. Распакуй папки блоков рядом или укажи --b-dir и --d-dir.")
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        loaded = importlib.import_module(module)
        if Path(loaded.__file__).resolve().parent != directory:
            raise ValueError(f"Загружен другой {module}. Запусти E в отдельном процессе.")
    return sys.modules["ollama_client"]


def live_d(args, parser):
    from answer_schema import strict_json
    if args.manual_file is None and args.retriever is None:
        parser.error("Для нового вопроса нужен --manual-file или --retriever.")
    question = args.question
    if question is None:
        print("Вопрос: ", end="", flush=True, file=sys.stderr if args.json else sys.stdout)
        question = input()
    if not question.strip():
        parser.error("Введите непустой вопрос.")
    command = [sys.executable, str(args.d_dir / "app.py"), "--json", "--question", question,
               "--a-dir", str(args.a_dir), "--b-dir", str(args.b_dir), "--c-dir", str(args.c_dir),
               "--base-url", args.base_url, "--timeout", str(args.timeout)]
    for flag, value in (("--manual-file", args.manual_file), ("--retriever", args.retriever), ("--db", args.db),
                        ("--conversation", args.conversation), ("--model", args.model), ("--num-ctx", args.num_ctx)):
        if value is not None:
            command.extend([flag, str(value)])
    completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if not completed.stdout.strip():
        raise ValueError(completed.stderr.strip() or "D завершился без отчёта.")
    obj = strict_json(completed.stdout)
    if not isinstance(obj, dict):
        raise ValueError("Из D ожидался JSON-отчёт.")
    return obj, obj.get("output_file") or "block D"


def show(report):
    print(f"Блок E: {report['state']}  |  переход: {report['next_step']}")
    if report.get("question"):
        print("Вопрос:", report["question"])
    for check in report["checks"]:
        review = check["semantic"]
        print(f"Попытка D {check['generation_attempt']}. Формат и ссылки: {check['formal']} "
              f"({check['formal_backend']}). Числа: {check['numbers']}. Смысл: {review['state']} ({review['method']}).")
        for issue in check["issues"]:
            print("  •", issue)
    if report["state"] == "passed":
        print("Проверенный статус ответа:", report["verified_answer"]["status"])
        review = report["checks"][-1]["semantic"]["review"]
        for row in sorted(review["claim_checks"], key=lambda item: item["index"]):
            claim = report["verified_answer"]["claims"][row["index"] - 1]
            print(f"  [{row['index']}] {claim['text']}  ({row['verdict']})")
        print("Полнота:", review["coverage"]["reason"])
        print("Выбор статуса:", review["status"]["reason"])
    elif report["issues"] and (not report["checks"] or report["issues"] != report["checks"][-1]["issues"]):
        for issue in report["issues"]:
            print("  •", issue)
    if report.get("repair"):
        print("Исправление D:", report["repair"]["state"], "(сохранённое)" if report["repair"]["cached"] else "")
    print("Отчёт:", report["output_file"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-last-d", action="store_true", help="Последний отчёт D, включая неудачный запуск")
    mode.add_argument("--draft-file", type=Path, help="Полный JSON-отчёт block-d-v1")
    mode.add_argument("--question", help="Новый вопрос через всю цепочку")
    mode.add_argument("--demo", metavar="CASE", help="Учебный черновик, например rent или wrong-amount. Список: --demo list")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manual-file", type=Path, help="Заранее подобранные фрагменты C для нового вопроса")
    source.add_argument("--retriever", help="Адаптер C для нового вопроса")
    parser.add_argument("--context-file", type=Path, help="Сверить D с исходным полным отчётом C")
    parser.add_argument("--semantic", choices=("qwen", "manual"), default=None)
    parser.add_argument("--review-file", type=Path, help="Заполненный пакет ручной рецензии")
    parser.add_argument("--review-form", type=Path, help="Куда записать пакет, если требуется ручная оценка")
    parser.add_argument("--guardrails", action="store_true", help="Запустить формальные проверки через Guardrails AI")
    parser.add_argument("--repair", action=argparse.BooleanOptionalAction, default=None,
                        help="Разрешить одно исправление в пределах двух генераций D")
    parser.add_argument("--judge-model", help="Модель рецензента. По умолчанию используется модель D")
    parser.add_argument("--model", help="Модель для нового вопроса и, по умолчанию, рецензента")
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--num-ctx", type=int, help="Окно D при новом вопросе")
    parser.add_argument("--repair-num-ctx", type=int, help="Окно D для исправления")
    parser.add_argument("--judge-num-ctx", type=int, help="Окно рецензента, по умолчанию максимум из 16384 и окна D")
    parser.add_argument("--judge-num-predict", type=int, default=2048)
    parser.add_argument("--conversation", help="ID диалога")
    parser.add_argument("--db", type=Path, help="SQLite блока A. При --from-last-d читать D только из этой БД")
    for letter in "abcd":
        parser.add_argument("--" + letter + "-dir", type=Path, default=PROJECT / ("block " + letter.upper()))
    parser.add_argument("--data-dir", type=Path, default=HERE / "data", help="Журнал исправлений и отчёты E")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    http = load_blocks(args.b_dir, args.d_dir)
    from evidence import generator_settings
    from examples import CASES, example_report
    from report_io import latest_d, read_object, write_json
    from verification import verify

    if args.demo == "list":
        print(", ".join(CASES))
        return 0
    if args.demo is not None and args.demo not in CASES:
        parser.error("Варианты --demo: " + ", ".join(CASES))
    if (args.from_last_d or args.draft_file or args.demo) and (args.manual_file or args.retriever):
        parser.error("Для сохранённого черновика источники берутся из D. Поиск задаётся при новом вопросе.")
    if args.review_file and args.semantic == "qwen":
        parser.error("--review-file включает ручную смысловую оценку.")
    mode_name = args.semantic or ("manual" if args.review_file else "qwen")
    allow_repair = args.repair if args.repair is not None else (not args.demo and mode_name == "qwen")
    model = args.model or os.environ.get("QWEN_MODEL", "qwen3.5:4b")
    if args.demo:
        draft, origin = example_report(args.demo, args.d_dir, http, model), "demo/" + args.demo
    elif args.draft_file:
        draft, origin = read_object(args.draft_file), str(args.draft_file.resolve())
    elif args.question is not None or args.manual_file or args.retriever:
        draft, origin = live_d(args, parser)
    else:
        draft, origin = latest_d(args.db or args.a_dir / "data" / "chat.sqlite3", args.d_dir / "data" / "drafts",
                                 args.conversation, db_only=args.db is not None)

    judge = repair = None
    if draft.get("state") == "draft_ready":
        try:
            config = generator_settings(draft)
        except ValueError:
            config = None  # verify запишет input_error с конкретной причиной.
        if config is not None:
            original_model, d_window = config["model"], config["num_ctx"]
            if mode_name == "qwen":
                judge = http.OllamaClient(http.Settings(model=args.judge_model or args.model or original_model,
                    base_url=args.base_url, timeout=args.timeout,
                    num_ctx=args.judge_num_ctx if args.judge_num_ctx is not None else max(16384, d_window),
                    num_predict=args.judge_num_predict, think="off"))
            if allow_repair:
                repair = http.OllamaClient(http.Settings(model=original_model, base_url=args.base_url,
                    timeout=args.timeout, num_ctx=args.repair_num_ctx if args.repair_num_ctx is not None else d_window,
                    num_predict=config["num_predict"], think=config["think"]))

    output = args.output or args.data_dir / "reviews" / (uuid4().hex + ".json")
    protected = {p.resolve() for p in (args.draft_file, args.context_file, args.review_file, args.manual_file, args.db) if p}
    protected.add((args.data_dir / "repairs.sqlite3").resolve())
    protected.add((args.a_dir / "data" / "chat.sqlite3").resolve())
    if not args.demo:
        protected.add(Path(origin).resolve())
    targets = [p.resolve() for p in (output, args.review_form) if p is not None]
    if protected.intersection(targets) or len(set(targets)) != len(targets):
        parser.error("Выбери отдельные файлы для отчёта E и формы рецензии.")
    review = verify(draft, mode=mode_name, guardrails=args.guardrails, judge=judge, repair_client=repair,
                    prefer_calculator=not (args.judge_model or args.semantic),
                    prefer_catalog=not (args.judge_model or args.semantic),
                    ledger_path=args.data_dir / "repairs.sqlite3",
                    human_review=read_object(args.review_file) if args.review_file else None,
                    original_c=read_object(args.context_file) if args.context_file else None)
    review.update(origin=origin, output_file=str(output.resolve()))
    if args.review_form and "review_packet" in review:
        review["review_form_file"] = str(write_json(args.review_form, review["review_packet"]))
    write_json(output, review)
    if args.json:
        print(json.dumps(review, ensure_ascii=False, indent=2))
    else:
        if args.demo:
            print("Учебный черновик:", args.demo)
        show(review)
    return 0 if review["state"] == "passed" else (2 if review["state"] in ("review_required", "validation_failed") else 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print("Ошибка:", exc, file=sys.stderr)
        raise SystemExit(1)
    except (EOFError, KeyboardInterrupt):
        print("Работа завершена.", file=sys.stderr)
        raise SystemExit(130)
