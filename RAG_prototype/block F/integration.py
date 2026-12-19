"""Подключение существующих блоков и запуск проверки E на их обычных входах."""

from datetime import datetime
import importlib
import importlib.util
from pathlib import Path
import sqlite3
import subprocess
import sys


def load_app(directory, module_name):
    path = Path(directory).resolve() / "app.py"
    if not path.is_file():
        raise ValueError(f"Не найден {path}. Распакуй папки блоков рядом или укажи соответствующий --*-dir.")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_dependencies(args):
    e_cli = load_app(args.e_dir, "_rag_e_for_f")
    http = e_cli.load_blocks(args.b_dir, args.d_dir)
    for name in ("report_io", "evidence", "semantic", "verification"):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve().parent != args.e_dir.resolve():
            raise ValueError(f"Загружен другой {name}. Запусти F отдельным процессом.")
    return e_cli, http


def open_store(args, *, create=False):
    path = args.db or args.a_dir / "data" / "chat.sqlite3"
    if not create and not path.is_file():
        return None
    b_cli = load_app(args.b_dir, "_rag_b_for_f")
    _, store_class = b_cli.load_block_a(args.a_dir)
    return store_class(path)


def review_d(draft, args, http, origin):
    from evidence import generator_settings
    from report_io import read_object, write_json
    from verification import verify

    judge = repair = None
    mode = args.semantic or ("manual" if args.review_file else "qwen")
    allow_repair = args.repair if args.repair is not None else mode == "qwen"
    if draft.get("state") == "draft_ready":
        # Некорректный вход передаётся verify, который вернёт диагностический отчёт.
        try:
            config = generator_settings(draft)
        except ValueError:
            config = None
        if config is not None:
            model, window = config["model"], config["num_ctx"]
            if mode == "qwen":
                judge = http.OllamaClient(http.Settings(
                    model=args.judge_model or args.model or model, base_url=args.base_url,
                    timeout=args.timeout,
                    num_ctx=args.judge_num_ctx if args.judge_num_ctx is not None else max(16384, window),
                    num_predict=args.judge_num_predict, think="off"))
            if allow_repair:
                repair = http.OllamaClient(http.Settings(
                    model=model, base_url=args.base_url, timeout=args.timeout,
                    num_ctx=args.repair_num_ctx if args.repair_num_ctx is not None else window,
                    num_predict=config["num_predict"], think=config["think"]))
    report = verify(
        draft, judge=judge, mode=mode, guardrails=args.guardrails, repair_client=repair,
        prefer_calculator=not (args.judge_model or args.semantic),
        prefer_catalog=not (args.judge_model or args.semantic),
        ledger_path=args.e_data_dir / "repairs.sqlite3",
        human_review=read_object(args.review_file) if args.review_file else None,
        original_c=read_object(args.context_file) if args.context_file else None)
    from uuid import uuid4
    output = args.e_data_dir / "reviews" / (uuid4().hex + ".json")
    report.update(origin=str(origin), output_file=str(output.resolve()))
    write_json(output, report)
    return report, str(output.resolve())


def new_d(question, args):
    """Использует штатный CLI D, передавая общий диалог и настройки обоих вызовов."""
    from answer_schema import strict_json
    import os

    command = [sys.executable, str(args.d_dir / "app.py"), "--json", "--question", question,
               "--a-dir", str(args.a_dir), "--b-dir", str(args.b_dir), "--c-dir", str(args.c_dir),
               "--base-url", args.base_url, "--timeout", str(args.timeout)]
    options = (("--manual-file", args.manual_file), ("--retriever", args.retriever), ("--db", args.db),
               ("--conversation", args.conversation), ("--model", args.model), ("--num-ctx", args.num_ctx),
               ("--num-predict", args.num_predict), ("--b-num-ctx", args.b_num_ctx),
               ("--top-k", args.top_k), ("--max-fragments", args.max_fragments))
    for flag, value in options:
        if value is not None:
            command.extend([flag, str(value)])
    result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if not result.stdout.strip():
        raise ValueError(result.stderr.strip() or "Блок D завершился без отчёта.")
    draft = strict_json(result.stdout)
    if not isinstance(draft, dict):
        raise ValueError("Блок D вернул неожиданный формат отчёта.")
    return draft, draft.get("output_file") or "block D"


def latest_e(args):
    from report_io import read_object

    candidates = []
    for path in (args.e_data_dir / "reviews").glob("*.json"):
        report = read_object(path)
        if args.conversation and report.get("conversation_id") != args.conversation:
            continue
        if args.db is not None and not request_in_db(report, args.db):
            continue
        created = report.get("created_at")
        if not isinstance(created, str):
            raise ValueError(f"В {path} отсутствует время E. Выбери нужный файл через --e-file.")
        candidates.append((datetime.fromisoformat(created).timestamp(), str(path.resolve()), report))
    if not candidates:
        raise ValueError("Отчёт E не найден. Запусти E или передай --e-file с полным JSON-отчётом.")
    _, path, report = max(candidates, key=lambda item: (item[0], item[1]))
    return report, path


def request_in_db(report, path):
    from contextlib import closing

    path = Path(path).resolve()
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='messages' AND type='table'").fetchone():
            return False
        return db.execute(
            "SELECT 1 FROM messages WHERE id=? AND request_id=? AND conversation_id=? AND role='user'",
            (report.get("source_message_id"), report.get("request_id"), report.get("conversation_id"))).fetchone() is not None


def original_d(report, args):
    """По возможности связывает старый отчёт E с его исходным D без вызова модели."""
    from report_io import read_object
    from answer_schema import strict_json
    from contextlib import closing

    origin = report.get("origin")
    if isinstance(origin, str) and Path(origin).is_file() and Path(origin).suffix.lower() == ".json":
        return read_object(origin)
    db_path = args.db or args.a_dir / "data" / "chat.sqlite3"
    if db_path.is_file():
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='block_d_runs' AND type='table'").fetchone():
                rows = db.execute("SELECT report_json FROM block_d_runs WHERE request_id=? ORDER BY rowid DESC",
                                  (report.get("request_id"),))
                fallback = None
                for row in rows:
                    draft = strict_json(row[0])
                    if (draft.get("context_sha256") == report.get("context_sha256") and
                            draft.get("source_message_id") == report.get("source_message_id")):
                        fallback = fallback or draft
                        if report.get("repair") or draft.get("draft") == report.get("verified_answer"):
                            return draft
                # При известном исходном контексте расхождение должен разобрать checked_e.
                return fallback
    return None


def demo_e(name, args, http):
    """Явно учебные ответы и ручные рецензии для проверки оформления без Ollama."""
    from examples import example_report
    from semantic import candidate_key
    from verification import verify

    case = "wrong-amount" if name == "rejected" else name
    draft = example_report(case, args.d_dir, http, "handwritten-demo")
    answer = draft["draft"]
    review = {
        "claim_checks": [{"index": index, "verdict": "supported", "reason": "Учебная ручная разметка.",
                          "evidence": [claim["citations"][0]]}
                         for index, claim in enumerate(answer["claims"], 1)],
        "coverage": {"verdict": "pass", "reason": "Учебная ручная разметка полноты.", "evidence": []},
        "status": {"verdict": "pass", "reason": "Учебная ручная разметка статуса.", "evidence": []}}
    report = verify(draft, mode="manual", human_review={
        "candidate_sha256": candidate_key(draft["input"], answer), "review": review})
    report["origin"] = "demo/" + name
    return report, draft
