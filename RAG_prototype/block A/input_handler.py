"""Входная точка блока A: вопрос обычным текстом -> сохранённый запрос."""

from models import normalize_explicit_fields
from storage import ChatStore


def handle_user_message(
    store: ChatStore,
    conversation_id: str,
    text: str,
    explicit_fields: dict | None = None,
    *,
    allow_correction: bool = False,
):
    """Полей нет -> прежние значения сохраняются; None -> явная очистка.

    Для обычного вопроса достаточно первых трёх аргументов. Автоматическое
    извлечение сведений из вопроса относится к блоку B и здесь не выполняется.
    explicit_fields сохранён для совместимости со структурированным вводом
    прежней версии; CLI его не запрашивает и не заполняет.
    allow_correction=True означает подтверждённое исправление текущей задачи.
    Для другой задачи нужен новый conversation_id.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Введите непустой вопрос.")
    fields = normalize_explicit_fields(explicit_fields)
    return store.add_user_turn(
        conversation_id, text, fields, allow_correction=allow_correction
    )
