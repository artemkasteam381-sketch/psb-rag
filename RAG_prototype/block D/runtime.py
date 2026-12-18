"""Загрузка уже существующих A/B/C и общий журнал черновиков D."""

import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from answer_schema import strict_json


def load_http_client(b_dir):
    directory = Path(b_dir).resolve()
    if not (directory / "ollama_client.py").is_file():
        raise ValueError(f"Нет {directory / 'ollama_client.py'}. Папки block B и block D должны лежать рядом")
    sys.path.insert(0, str(directory))
    module = importlib.import_module("ollama_client")
    if Path(module.__file__).resolve().parent != directory:
        raise ValueError("Импортирован другой ollama_client. Запусти app.py отдельным процессом")
    return module


def load_pipeline(a_dir, b_dir, c_dir):
    directory = Path(c_dir).resolve()
    if not (directory / "app.py").is_file():
        raise ValueError(f"Нет {directory / 'app.py'}. Положи block D рядом с block C")
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("_rag_c_for_d", directory / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ("context_builder", "retrievers"):
        imported = sys.modules.get(name)
        if imported is None or Path(imported.__file__).resolve().parent != directory:
            raise ValueError("Импортирован другой модуль C. Запусти app.py отдельным процессом")
    b_module = module.load_block_b(b_dir)
    handler, store_class = b_module.load_block_a(a_dir)
    return module, b_module, handler, store_class


def add_model_arguments(parser):
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL", "qwen3.5:4b"))
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--num-ctx", type=int, help="По умолчанию окно, выбранное в C, либо 8192")
    parser.add_argument("--num-predict", type=int, help="По умолчанию резерв ответа C, либо 1024")
    parser.add_argument("--think", choices=["off", "on", "default"], default="off")


def make_client(http_module, args, context=None):
    config = (context or {}).get("settings", {})
    settings = http_module.Settings(
        model=args.model, base_url=args.base_url, timeout=args.timeout, think=args.think,
        num_ctx=args.num_ctx if args.num_ctx is not None else config.get("context_window", 8192),
        num_predict=args.num_predict if args.num_predict is not None else config.get("answer_reserve", 1024),
    )
    return http_module.OllamaClient(settings)


def init_d_log(store):
    with store.connection() as connection:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS block_d_runs (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id),
                source_message_id TEXT NOT NULL REFERENCES messages(id), request_id TEXT NOT NULL,
                state TEXT NOT NULL, report_json TEXT NOT NULL
            )""")


def latest_c(store, conversation_id=None):
    with store.connection() as connection:
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='block_c_runs'").fetchone() is None:
            raise ValueError("В этой базе ещё нет C. Сначала запусти C или используй --demo rent")
        where, parameters = (" WHERE conversation_id = ?", (conversation_id,)) if conversation_id else ("", ())
        row = connection.execute("SELECT report_json FROM block_c_runs" + where + " ORDER BY rowid DESC LIMIT 1", parameters).fetchone()
    if row is None:
        raise ValueError("Отчёт C не найден. Сначала подготовь контекст в C")
    return strict_json(row["report_json"])


def last_d(store, conversation_id):
    with store.connection() as connection:
        row = connection.execute("SELECT report_json FROM block_d_runs WHERE conversation_id = ? ORDER BY rowid DESC LIMIT 1", (conversation_id,)).fetchone()
    return strict_json(row["report_json"]) if row else None


def save_d_report(report, here, output=None, store=None):
    path = Path(output) if output else Path(here) / "data" / "drafts" / (str(report["request_id"]) + "_" + uuid4().hex[:8] + ".json")
    report["output_file"] = str(path.resolve())
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if store is not None:
        with store.connection() as connection:
            with connection:
                connection.execute("INSERT INTO block_d_runs VALUES (?, ?, ?, ?, ?, ?)",
                                   (str(uuid4()), report["conversation_id"], report["source_message_id"], report["request_id"], report["state"], encoded))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")
    return path
