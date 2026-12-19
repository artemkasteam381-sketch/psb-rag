"""Связывает поисковые пункты с исходными документами и зависимостями C."""

from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Ошибка JSONL в {path}, строка {number}.") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Ожидался объект в {path}, строка {number}.")
                rows.append(row)
    return rows


class Catalog:
    def __init__(self, repository, c_directory=ROOT / "block C"):
        self.repository = Path(repository).resolve()
        documents_file = self.repository / "parsed/documents.json"
        raw_documents = documents_file.read_bytes()
        self.documents = json.loads(raw_documents.decode("utf-8-sig"))
        if not isinstance(self.documents, list) or not self.documents:
            raise ValueError("В parsed/documents.json ожидается непустой список документов.")
        self.points = read_jsonl(self.repository / "parsed/generation_points.jsonl")
        if not self.points:
            raise ValueError("В generation_points.jsonl отсутствуют поисковые пункты.")
        sys.path.insert(0, str(Path(c_directory).resolve()))
        exporter = importlib.import_module("export_fragments")
        if Path(exporter.__file__).resolve().parent != Path(c_directory).resolve():
            raise ValueError("Загружен другой export_fragments. Запусти приложение в отдельном процессе.")
        self.chunks = exporter.convert_documents(self.documents)
        self.by_point = {}
        nodes, document_ids = {}, set()
        for document in self.documents:
            identifier = document["metadata"]["document_id"]
            if identifier in document_ids or document.get("parse_status") == "failed":
                raise ValueError("Повтор документа или ошибка его парсинга в documents.json.")
            document_ids.add(identifier)
            for node in document["nodes"]:
                if node["id"] in nodes:
                    raise ValueError("Повтор node ID в documents.json.")
                nodes[node["id"]] = (identifier, node)
        for point in self.points:
            identifier = point.get("point_id")
            if not isinstance(identifier, str) or identifier in self.by_point:
                raise ValueError("Отсутствует или повторяется point_id.")
            if point.get("node_id") not in nodes:
                raise ValueError("Пункт ссылается на неизвестный узел. " + identifier)
            document_id, node = nodes[point["node_id"]]
            prefix = point["node_id"] + "#point-"
            if not identifier.startswith(prefix) or not identifier[len(prefix):].isdigit():
                raise ValueError("Неизвестный формат границ пункта. " + identifier)
            start = int(identifier[len(prefix):])
            text = point.get("text")
            if (point.get("document_id") != document_id or point.get("reference") != node["reference"] or
                    not isinstance(text, str) or not text.strip() or node["own_text"][start:start + len(text)] != text):
                raise ValueError("Текст или реквизиты пункта отличаются от исходного документа. " + identifier)
            linked = point.get("chunk_ids")
            if not isinstance(linked, list) or not linked:
                raise ValueError("У пункта отсутствуют исходные chunk IDs. " + identifier)
            for chunk_id in linked:
                if chunk_id not in self.chunks or self.chunks[chunk_id]["metadata"]["node_id"] != point["node_id"]:
                    raise ValueError("Связь пункта с чанком повреждена. " + identifier)
            self.by_point[identifier] = point
        self.summary = {
            "documents": len(self.documents), "points": len(self.points), "chunks": len(self.chunks),
            "documents_file": str(documents_file),
            "documents_sha256": hashlib.sha256(raw_documents).hexdigest(),
        }
        # Поиск и проверяющий читают одинаковый формат индекса независимо от top_k.
        path = ROOT / "block D" / "contract_lookup.py"
        spec = importlib.util.spec_from_file_location("_rag_contract_lookup", path)
        rules = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rules)
        self.contract_index = rules.build_index(self.documents, self.summary["documents_sha256"])
        self._missing_number = rules.missing_number
        self._scoped_documents = rules.scoped_documents

    def scoped_documents(self, query):
        return self._scoped_documents(query, self.contract_index, self.documents)

    def missing_contract(self, query):
        number = self._missing_number(query, self.contract_index)
        if number:
            return {"number": number, "index": deepcopy(self.contract_index)}
        return None

    def context(self, search_result, top_k):
        """Отдаёт C исходные чанки с полными группами условий и предков."""
        hits, selected = [], set()

        def include(identifier):
            if identifier in selected:
                return
            if identifier not in self.chunks:
                raise ValueError("Не найден обязательный связанный фрагмент. " + identifier)
            selected.add(identifier)
            for required in self.chunks[identifier]["required_ids"]:
                include(required)

        for source in search_result["sources"]:
            point = self.by_point.get(source.get("point_id"))
            if point is None or source.get("text") != point["text"]:
                raise ValueError("Поиск вернул неизвестный или изменённый пункт.")
            # Остальные части этого узла добавятся по обязательным связям C.
            primary = point["chunk_ids"][0]
            if primary not in hits:
                hits.append(primary)
                include(primary)
            if len(hits) >= top_k:
                break
        support = [identifier for identifier in self.chunks if identifier in selected and identifier not in hits]
        return {"hits": [deepcopy(self.chunks[i]) for i in hits],
                "context_chunks": [deepcopy(self.chunks[i]) for i in support],
                "retrieval": deepcopy(search_result.get("retrieval", {}))}
