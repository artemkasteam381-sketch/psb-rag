"""Чтение результатов D без изменения истории диалога и атомарная запись отчётов E."""

from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from answer_schema import strict_json


def read_object(path):
    obj = strict_json(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"Ожидался объект JSON в файле {path}.")
    return obj


def latest_d(db_path, draft_directory, conversation=None, db_only=False):
    db_path = Path(db_path).resolve()

    def candidates():
        if db_path.is_file():
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as connection:
                if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='block_d_runs'").fetchone():
                    where = " WHERE conversation_id = ?" if conversation else ""
                    row = connection.execute("SELECT report_json FROM block_d_runs" + where + " ORDER BY rowid DESC LIMIT 1",
                                             (conversation,) if conversation else ()).fetchone()
                    if row:
                        yield strict_json(row[0]), str(db_path)
        if not db_only:
            # Демонстрационные и файловые запуски D могут существовать только в data/drafts.
            for path in Path(draft_directory).glob("*.json"):
                obj = read_object(path)
                if conversation is None or obj.get("conversation_id") == conversation:
                    yield obj, str(path)

    def timestamp(item):
        if not isinstance(item[0], dict) or not isinstance(item[0].get("created_at"), str):
            raise ValueError("В отчёте D отсутствует created_at. Выбери исходный файл через --draft-file.")
        return datetime.fromisoformat(item[0]["created_at"]).timestamp()
    latest = max(candidates(), key=timestamp, default=None)
    if latest is None:
        raise ValueError("Отчёт D не найден. Сначала запусти D или передай --draft-file с его JSON.")
    return latest


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    return path.resolve()
