"""Одна корректировка тем же генератором; резервирование перед HTTP-вызовом."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from answer_generator import PROMPT_PATH, compact, system_message
from answer_schema import ANSWER_SCHEMA, strict_json
from evidence import digest


def repair_key(report):
    identity = [report[k] for k in ("conversation_id", "request_id", "source_message_id", "created_at", "context_sha256")]
    return digest(compact([*identity, report["settings"]["model"], report["prompt_sha256"],
                           report["schema_sha256"], report["attempts"][-1]["raw_response"]]))


def existing_repair(report, ledger_path):
    if ledger_path is None or not Path(ledger_path).is_file():
        return None
    with closing(sqlite3.connect(Path(ledger_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='repairs'").fetchone():
            return None
        row = db.execute("SELECT outcome FROM repairs WHERE original_d = ?", (repair_key(report),)).fetchone()
    if not row:
        return None
    if row[0] is None:
        return {"number": 2, "cached": True, "state": "reserved",
                "error": "Попытка уже зарезервирована. Её результат пока неизвестен."}
    return dict(strict_json(row[0]), cached=True)


def repair_once(report, payload, issues, client, ledger_path):
    if len(report["attempts"]) != 1:
        raise ValueError("D уже исчерпал две попытки.")
    if ledger_path is None:
        raise ValueError("Для исправления нужен журнал повторов.")
    previous = existing_repair(report, ledger_path)
    if previous is not None:
        return previous
    if (report.get("prompt_sha256") != hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()
            or report.get("schema_sha256") != digest(compact(ANSWER_SCHEMA))):
        raise ValueError("Установленная инструкция или схема D отличается от исходной.")
    if client.settings.model != report["settings"]["model"]:
        raise ValueError("Для исправления нужна та же модель D.")
    user = compact(dict(payload, validation_feedback="\n".join(issues)))
    system = system_message()
    total = len(user.encode()) + len(system.encode()) + 128 + client.settings.num_predict
    attempt = {"number": 2, "model": client.settings.model, "feedback": issues,
               "context_sha256": report["context_sha256"], "total_bound": total,
               "context_window": client.settings.num_ctx, "answer_reserve": client.settings.num_predict}
    if total > client.settings.num_ctx:
        raise ValueError(f"Для исправления нужно окно не менее {total} по оценке D. Увеличь --repair-num-ctx.")
    key = repair_key(report)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS repairs (original_d TEXT PRIMARY KEY, outcome TEXT)")
            inserted = db.execute("INSERT OR IGNORE INTO repairs VALUES (?, NULL)", (key,)).rowcount
            if not inserted:
                saved = db.execute("SELECT outcome FROM repairs WHERE original_d = ?", (key,)).fetchone()[0]
                if saved is None:
                    return dict(attempt, cached=True, state="reserved",
                                error="Попытка уже зарезервирована. Её результат пока неизвестен.")
                return dict(strict_json(saved), cached=True)
        # Запись уже зафиксирована. Параллельный процесс не сможет вызвать D повторно.
        started = perf_counter()
        try:
            response = client.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], ANSWER_SCHEMA)
            attempt.update(state="generated", raw_response=response["message"]["content"],
                           metrics={k: response[k] for k in ("model", "prompt_eval_count", "eval_count", "done_reason") if k in response})
        except (RuntimeError, OSError) as exc:
            attempt.update(state="generation_error", error=str(exc))
        attempt["elapsed_seconds"] = round(perf_counter() - started, 4)
        with db:
            db.execute("UPDATE repairs SET outcome = ? WHERE original_d = ?", (json.dumps(attempt, ensure_ascii=False), key))
    return dict(attempt, cached=False)
