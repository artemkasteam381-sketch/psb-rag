"""Файлы ответа и атомарная запись окончательной реплики в существующую SQLite A."""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from uuid import uuid4

from answer_generator import compact
from answer_schema import strict_json
from final_answer import render, verification_label
from report_io import write_json


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def init_publications(store):
    with store.connection() as connection:
        with connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS block_f_publications (
                request_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                source_message_id TEXT NOT NULL REFERENCES messages(id),
                assistant_message_id TEXT NOT NULL UNIQUE REFERENCES messages(id),
                publication_hash TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")


def publish(report, store):
    """Сохраняет реплику и её происхождение в одной транзакции с блокировкой писателя."""
    if report["state"] != "ready" or report["demo"]:
        return {"state": "not_saved", "reason": "Для публикации нужен рабочий ответ после проверки E."}
    init_publications(store)
    with store.connection() as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            user = connection.execute(
                "SELECT seq,content FROM messages WHERE id=? AND conversation_id=? AND request_id=? AND role='user'",
                (report["source_message_id"], report["conversation_id"], report["request_id"])).fetchone()
            if user is None:
                return {"state": "not_saved", "reason": "Исходный вопрос отсутствует в выбранной базе A."}
            if user["content"] != report["question"]:
                return {"state": "conflict", "reason": "Текст исходного вопроса отличается от вопроса E."}
            saved = connection.execute("SELECT * FROM block_f_publications WHERE request_id=?",
                                       (report["request_id"],)).fetchone()
            if saved:
                message = connection.execute("SELECT * FROM messages WHERE id=?", (saved["assistant_message_id"],)).fetchone()
                if (saved["publication_hash"] != report["publication_hash"] or message is None or
                        message["content"] != report["text"] or message["role"] != "assistant" or
                        message["conversation_id"] != report["conversation_id"] or message["request_id"] != report["request_id"]):
                    return {"state": "conflict", "reason": "Для этого запроса уже сохранён другой ответ."}
                return {"state": "already_saved", "assistant_message_id": saved["assistant_message_id"]}
            if connection.execute("SELECT 1 FROM messages WHERE request_id=? AND role='assistant'",
                                  (report["request_id"],)).fetchone():
                return {"state": "conflict", "reason": "Для этого запроса уже есть реплика ассистента, например уточнение B."}
            if connection.execute("SELECT 1 FROM messages WHERE conversation_id=? AND role='user' AND seq>?",
                                  (report["conversation_id"], user["seq"])).fetchone():
                return {"state": "conflict", "reason": "В диалоге уже есть более поздний вопрос. Поздний ответ сохранён в файлах F."}
            message_id = str(uuid4())
            now = datetime.now(timezone.utc).isoformat()
            publication = {"state": "saved", "assistant_message_id": message_id}
            record = dict(report, publication=publication)
            connection.execute(
                "INSERT INTO messages(id,conversation_id,request_id,role,content,created_at) VALUES(?,?,?,'assistant',?,?)",
                (message_id, report["conversation_id"], report["request_id"], report["text"], now))
            connection.execute("INSERT INTO block_f_publications VALUES(?,?,?,?,?,?,?)", (
                report["request_id"], report["conversation_id"], report["source_message_id"], message_id,
                report["publication_hash"], compact(record), now))
    return publication


def save_final(report, directory, store=None, *, history=True):
    """Сначала сохраняет проверяемые файлы, затем историю, затем квитанцию записи."""
    bundle = Path(directory).resolve() / "answers" / uuid4().hex
    bundle.mkdir(parents=True)
    report.update(output_file=str(bundle / "report.json"), markdown_file=str(bundle / "answer.md"))
    for source in report["sources"]:
        source["file"] = str(bundle / source["relative_path"])
        write_text(source["file"], source["text"])
    markdown = render(report, markdown=True)
    if report["demo"]:
        markdown = "Учебный пример с заранее заданными ответом и рецензией.\n\n" + markdown
    if report["state"] == "ready":
        markdown += "\n" + verification_label(report) + "\n"
    write_text(report["markdown_file"], markdown)
    # После сбоя в следующей транзакции этот файл остаётся пригоден для просмотра.
    write_json(report["output_file"], report)
    if report["demo"]:
        report["publication"] = {"state": "not_saved", "reason": "Учебный пример оформления."}
    elif report["state"] != "ready":
        report["publication"] = {"state": "not_saved", "reason": "В E отсутствует ответ, разрешённый к публикации F."}
    elif history and store is not None:
        try:
            report["publication"] = publish(report, store)
        except sqlite3.Error as exc:
            report["publication"] = {"state": "error", "reason": "Не удалось записать ответ в историю. " + str(exc)}
    elif not history:
        report["publication"] = {"state": "disabled", "reason": "Сохранение в историю выключено параметром --no-history."}
    else:
        report["publication"] = {"state": "not_saved", "reason": "Для этого запуска нет открытой базы диалога A."}
    write_json(report["output_file"], report)
    return report


def last_final(store, conversation):
    with store.connection() as connection:
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='block_f_publications'").fetchone()
        if not exists:
            return None
        row = connection.execute("SELECT report_json FROM block_f_publications WHERE conversation_id=? ORDER BY rowid DESC LIMIT 1",
                                 (conversation,)).fetchone()
    return strict_json(row[0]) if row else None


def show_source(report, selection):
    for source in report["sources"]:
        if str(source["number"]) == str(selection) or source["id"] == selection:
            print(f"[{source['number']}] {source['document']} — {source['section']}")
            print("ID", source["id"])
            print("\n" + source["text"])
            return
    raise ValueError("Такого источника нет в выбранном ответе. Укажи номер из ответа или его chunk ID.")
