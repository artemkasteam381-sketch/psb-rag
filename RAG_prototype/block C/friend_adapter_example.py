"""Шаблон для будущего поиска; пока это явная заглушка с ошибкой."""


def retrieve(query, *, top_k=5):
    # Здесь подключается реальный поиск друга, например:
    # from my_search import search
    # rows = search(query, limit=top_k)
    # return [
    #     {"id": row.chunk_id, "document": row.document_title,
    #      "section": row.section, "text": row.text,
    #      "metadata": {"document_id": row.document_id, "version_id": row.version_id},
    #      "required_ids": []}
    #     for row in rows
    # ]
    # Если фрагмент требует соседних условий/полного узла, вместо списка верни:
    # {"hits": [...], "context_chunks": [...]}, заполнив required_ids у hits.
    raise NotImplementedError("Подключи реальную функцию поиска в friend_adapter_example.py")
