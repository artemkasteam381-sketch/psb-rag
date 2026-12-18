"""Одинаковый интерфейс для ручной выдачи и будущего поиска друга."""

import importlib.util
import json
from pathlib import Path
import sys
from uuid import uuid4


class RetrievalError(ValueError):
    pass


def unpack_result(value):
    """Поиск возвращает список hits либо {hits: [...], context_chunks: [...]}.

    context_chunks — связанные части, необходимые для корректного чтения hits,
    а не дополнительные результаты ранжирования.
    """
    if isinstance(value, list):
        return value, []
    if not isinstance(value, dict) or not isinstance(value.get("hits"), list):
        raise RetrievalError("Нужен список фрагментов либо объект с hits и context_chunks")
    context = value.get("context_chunks", [])
    if not isinstance(context, list):
        raise RetrievalError("context_chunks должен быть списком")
    return value["hits"], context


class ManualRetriever:
    """Файл заранее выбранных фрагментов. Автоматического поиска здесь нет."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        unpack_result(self.data)

    @property
    def description(self):
        return {"mode": "manual", "file": str(self.path),
                "note": "Фрагменты заранее выбраны человеком; релевантность вопросу не вычисляется."}

    def retrieve(self, query, *, top_k=5):
        hits, context = unpack_result(self.data)
        # Не делаем вид, что фиксированный файл заново ранжируется по query.
        return {"hits": hits[:top_k], "context_chunks": [*hits[top_k:], *context]}


class FunctionRetriever:
    """Явно выбранная локальная Python-функция retrieve(query, *, top_k)."""

    def __init__(self, specification):
        try:
            path_text, name = specification.rsplit(":", 1)
        except ValueError as error:
            raise RetrievalError("Укажи --retriever 'путь/adapter.py:retrieve'") from error
        self.path = Path(path_text).resolve()
        if not self.path.is_file() or not name.isidentifier():
            raise RetrievalError("Не найден Python-файл адаптера либо неверно имя функции")
        spec = importlib.util.spec_from_file_location("_rag_retriever_" + uuid4().hex, self.path)
        if spec is None or spec.loader is None:
            raise RetrievalError("Не удалось загрузить адаптер поиска")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        sys.path.insert(0, str(self.path.parent))
        try:
            spec.loader.exec_module(module)
        except Exception as error:
            sys.modules.pop(spec.name, None)
            raise RetrievalError(f"Ошибка загрузки адаптера: {type(error).__name__}: {error}") from error
        finally:
            sys.path.pop(0)
        self.function = getattr(module, name, None)
        if not callable(self.function):
            raise RetrievalError("В адаптере нет указанной функции")
        self.name = name

    @property
    def description(self):
        return {"mode": "python_function", "file": str(self.path), "function": self.name}

    def retrieve(self, query, *, top_k=5):
        try:
            value = self.function(query, top_k=top_k)
        except Exception as error:
            raise RetrievalError(f"Ошибка поиска: {type(error).__name__}: {error}") from error
        unpack_result(value)
        return value
