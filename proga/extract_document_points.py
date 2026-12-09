"""Извлекает пункты из documents.json и связывает их с поисковыми чанками."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


# Форматы нумерации из mixed_txt_parser: 1., 3.4., 1), а).
NUMBERED_PARAGRAPH = re.compile(r"^(?:\d+(?:\.\d+)*[.)]|[а-яё]\))\s+", re.I)


def point_spans(node):
    """Границы отдельных пунктов внутри own_text и их строки в источнике."""
    paragraphs = node["paragraphs"]
    if not paragraphs:
        return

    start = offset = 0
    line = paragraphs[0]["line"]
    for paragraph in paragraphs:
        text = paragraph["text"]
        if offset and NUMBERED_PARAGRAPH.match(text.lstrip()):
            yield start, offset - 2, line
            start = offset
            line = paragraph["line"]
        # Парсер собирает own_text через '\n\n'.
        offset += len(text) + 2
    yield start, len(node["own_text"]), line


def iter_points(documents):
    """Обходит каждый узел один раз и сохраняет ID чанков из выгрузки."""
    for document in documents:
        chunks_by_node = defaultdict(list)
        for chunk in document["chunks"]:
            chunks_by_node[chunk["node_id"]].append(chunk)

        for node in document["nodes"]:
            own_text = node["own_text"]
            for start, end, line in point_spans(node):
                text = own_text[start:end]
                if not text.strip():
                    continue

                chunk_ids = []
                for chunk in chunks_by_node[node["id"]]:
                    overlap_start = max(start, chunk["start_in_node"])
                    overlap_end = min(end, chunk["end_in_node"])
                    if own_text[overlap_start:overlap_end].strip():
                        chunk_ids.append(chunk["id"])

                yield {
                    "point_id": f"{node['id']}#point-{start}",
                    "document_id": document["metadata"]["document_id"],
                    "node_id": node["id"],
                    "reference": node["reference"],
                    "line": line,
                    "text": text,
                    "chunk_ids": chunk_ids,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Путь к documents.json")
    parser.add_argument("--output", type=Path, help="Путь для записи JSONL")
    args = parser.parse_args()
    output = args.output or args.input.with_name("generation_points.jsonl")
    if output.resolve() == args.input.resolve():
        parser.error("Укажи другой выходной файл для JSONL.")

    with args.input.open(encoding="utf-8-sig") as file:
        documents = json.load(file)
    if not isinstance(documents, list):
        parser.error("В documents.json ожидается список документов.")

    points = list(iter_points(documents))
    with output.open("w", encoding="utf-8") as file:
        for point in points:
            file.write(json.dumps(point, ensure_ascii=False) + "\n")

    failed = sum(document.get("parse_status") == "failed" for document in documents)
    unlinked = sum(not point["chunk_ids"] for point in points)
    print(f"Документов: {len(documents)}. Пунктов: {len(points)}.")
    if failed:
        print(f"Документов с ошибкой парсинга: {failed}.")
    if unlinked:
        print(f"Пунктов без соответствующего поискового чанка: {unlinked}.")
    print(f"Результат сохранён в {output}")


if __name__ == "__main__":
    main()
