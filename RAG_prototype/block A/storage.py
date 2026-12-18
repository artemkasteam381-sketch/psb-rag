"""Локальное хранение: диалоги, неизменяемые реплики, история изменений полей."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from models import ContextConflict, FIELD_LABELS, utc_now


class ChatStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    request_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(request_id, role)
                );
                CREATE TABLE IF NOT EXISTS fact_updates (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id),
                    source_message_id TEXT NOT NULL REFERENCES messages(id),
                    field TEXT NOT NULL CHECK(field IN ('contract_number', 'counterparty', 'event_date')),
                    action TEXT NOT NULL CHECK(action IN ('set', 'clear')),
                    value_json TEXT,
                    created_at TEXT NOT NULL
                );
            """)

    @contextmanager
    def connection(self):
        con = sqlite3.connect(str(self.db_path), timeout=5)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
        finally:
            con.close()

    def create_conversation(self):
        conversation_id = str(uuid4())
        with self.connection() as con:
            with con:
                con.execute("INSERT INTO conversations VALUES (?, ?)", (conversation_id, utc_now()))
        return conversation_id

    @staticmethod
    def _require_conversation(con, conversation_id):
        if con.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone() is None:
            raise ValueError("Такого диалога нет. Создай новый или выбери существующий.")

    @staticmethod
    def _history(con, conversation_id):
        rows = con.execute(
            "SELECT id, request_id, role, content, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        return [dict(row) for row in rows]

    @staticmethod
    def _context(con, conversation_id):
        state = {field: None for field in FIELD_LABELS}
        rows = con.execute(
            "SELECT * FROM fact_updates WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        for row in rows:
            if row["action"] == "clear":
                state[row["field"]] = None
            else:
                fact = json.loads(row["value_json"])
                fact.update({
                    "source_message_id": row["source_message_id"],
                    "source_kind": "user_form",
                    "status": "user_stated",
                    "updated_at": row["created_at"],
                })
                state[row["field"]] = fact
        return state

    def get_history(self, conversation_id):
        with self.connection() as con:
            self._require_conversation(con, conversation_id)
            return self._history(con, conversation_id)

    def get_context(self, conversation_id):
        with self.connection() as con:
            self._require_conversation(con, conversation_id)
            return self._context(con, conversation_id)

    def get_fact_updates(self, conversation_id):
        with self.connection() as con:
            self._require_conversation(con, conversation_id)
            return [dict(row) for row in con.execute(
                "SELECT * FROM fact_updates WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
            )]

    def list_conversations(self):
        with self.connection() as con:
            return [dict(row) for row in con.execute(
                "SELECT * FROM conversations ORDER BY rowid DESC LIMIT 50"
            )]

    @staticmethod
    def _signature(fact):
        if fact is None:
            return None
        return (fact["value"], fact["precision"], fact["needs_clarification"],
                fact["raw"] if fact["value"] is None else None)

    def add_user_turn(self, conversation_id, content, normalized_fields, *, allow_correction=False):
        """Атомарно записывает реплику и поля; возвращает снимок входа блока B."""
        request_id, message_id, timestamp = str(uuid4()), str(uuid4()), utc_now()
        with self.connection() as con:
            with con:
                con.execute("BEGIN IMMEDIATE")
                self._require_conversation(con, conversation_id)
                history = self._history(con, conversation_id)
                context = self._context(con, conversation_id)
                changes = [
                    FIELD_LABELS[field]
                    for field, fact in normalized_fields.items()
                    if context[field] is not None
                    and self._signature(context[field]) != self._signature(fact)
                ]
                if changes and not allow_correction:
                    raise ContextConflict(
                        "Меняются уже заданные поля: " + ", ".join(changes)
                        + ". Для исправления явно подтверди замену; для другой задачи создай новый диалог."
                    )
                con.execute(
                    "INSERT INTO messages(id, conversation_id, request_id, role, content, created_at) "
                    "VALUES (?, ?, ?, 'user', ?, ?)",
                    (message_id, conversation_id, request_id, content, timestamp),
                )
                for field, fact in normalized_fields.items():
                    con.execute(
                        "INSERT INTO fact_updates(conversation_id, source_message_id, field, action, value_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (conversation_id, message_id, field, 'clear' if fact is None else 'set',
                         None if fact is None else json.dumps(fact, ensure_ascii=False), timestamp),
                    )
                current_message = {"id": message_id, "request_id": request_id, "role": "user",
                                   "content": content, "created_at": timestamp}
                return {
                    "request_id": request_id,
                    "conversation_id": conversation_id,
                    "current_message": current_message,
                    "history": history,  # Текущая реплика уже есть отдельно; не дублируем её.
                    "explicit_context": self._context(con, conversation_id),
                }

    def save_assistant_reply(self, conversation_id, request_id, content):
        """Вызывать после получения окончательного ответа, не для черновиков."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ответ должен быть непустым текстом.")
        with self.connection() as con:
            with con:
                con.execute("BEGIN IMMEDIATE")
                source = con.execute(
                    "SELECT 1 FROM messages WHERE conversation_id = ? AND request_id = ? AND role = 'user'",
                    (conversation_id, request_id),
                ).fetchone()
                if source is None:
                    raise ValueError("Пользовательский запрос не найден в этом диалоге.")
                if con.execute("SELECT 1 FROM messages WHERE request_id = ? AND role = 'assistant'", (request_id,)).fetchone():
                    raise ValueError("Окончательный ответ для этого запроса уже сохранён.")
                message_id = str(uuid4())
                con.execute(
                    "INSERT INTO messages(id, conversation_id, request_id, role, content, created_at) "
                    "VALUES (?, ?, ?, 'assistant', ?, ?)",
                    (message_id, conversation_id, request_id, content, utc_now()),
                )
                return message_id
