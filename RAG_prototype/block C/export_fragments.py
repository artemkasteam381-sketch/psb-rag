"""Адаптация parsed/documents.json из присланного psb-rag-main к формату C."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from context_builder import canonical_chunk


def convert_documents(documents):
    if not isinstance(documents, list):
        raise ValueError("В documents.json ожидается список разобранных документов")
    catalog = {}
    for document in documents:
        metadata = document["metadata"]
        original = document["original_text"]
        version = "sha256:" + hashlib.sha256(original.encode("utf-8")).hexdigest()
        chunks = document["chunks"]
        siblings = {}
        for chunk in chunks:
            siblings.setdefault(chunk["node_id"], []).append(chunk["id"])
        for chunk in chunks:
            required = []
            if chunk.get("requires_full_node_context"):
                required.extend(siblings[chunk["node_id"]])
            for ancestor in chunk.get("ancestor_ids", []):
                required.extend(siblings.get(ancestor, []))
            details = {
                "document_id": metadata["document_id"], "version_id": version,
                "source_file": metadata.get("file"), "source_type": metadata.get("source_type"),
                "node_id": chunk["node_id"], "parser_version": metadata.get("parser_version"),
                "source_line": chunk.get("source_line"), "source_url": chunk.get("source_url") or metadata.get("URL"),
                "exported_at": chunk.get("exported_at") or metadata.get("Дата выгрузки"),
                "reference_needs_review": chunk.get("reference_needs_review", False),
                "structure_needs_review": document.get("structure_needs_review", False),
                "requires_full_node_context": chunk.get("requires_full_node_context", False),
                "contains_prompt_injection": document.get("contains_prompt_injection", False),
            }
            for name in ("effective_from", "effective_to", "version_label"):
                if metadata.get(name) is not None:
                    details[name] = metadata[name]
            if chunk.get("editorial_notes"):
                details["editorial_notes"] = chunk["editorial_notes"]
            canonical = canonical_chunk({
                "id": chunk["id"], "document": metadata.get("title") or metadata["file"],
                "section": chunk.get("reference") or chunk.get("candidate_reference") or chunk["node_id"],
                "text": chunk["text"], "metadata": {key: value for key, value in details.items() if value is not None},
                "required_ids": [item for item in dict.fromkeys(required) if item != chunk["id"]],
            })
            if canonical["id"] in catalog and catalog[canonical["id"]] != canonical:
                raise ValueError("Конфликт ID в documents.json: " + canonical["id"])
            catalog[canonical["id"]] = canonical
    return catalog


def manual_selection(catalog, hit_ids):
    if not hit_ids:
        raise ValueError("Нужно выбрать хотя бы один ID фрагмента")
    identifiers = set()

    def visit(identifier):
        if identifier in identifiers:
            return
        if identifier not in catalog:
            raise ValueError("Неизвестный ID: " + identifier)
        identifiers.add(identifier)
        for required in catalog[identifier]["required_ids"]:
            visit(required)

    for identifier in hit_ids:
        visit(identifier)
    selected_hits = list(dict.fromkeys(hit_ids))
    return {"selection_mode": "manual", "hits": [catalog[item] for item in selected_hits],
            "context_chunks": [chunk for identifier, chunk in catalog.items()
                               if identifier in identifiers and identifier not in selected_hits]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--list", action="store_true", help="Показать ID для ручного выбора")
    parser.add_argument("--hit-id", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = convert_documents(json.loads(args.documents.read_text(encoding="utf-8-sig")))
    if args.list:
        for identifier, chunk in catalog.items():
            print(identifier, "—", chunk["document"], "—", chunk["section"])
        return
    if args.output is None:
        parser.error("Нужен --output либо --list")
    result = manual_selection(catalog, args.hit_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Сохранено:", args.output)
    print("Основных фрагментов:", len(result["hits"]), "; связанных:", len(result["context_chunks"]))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        print("Ошибка экспорта:", error, file=sys.stderr)
        raise SystemExit(1)
