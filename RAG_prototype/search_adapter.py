"""retrieve(query, top_k) для контракта C. Launcher передаёт адрес локального поиска."""

from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


@lru_cache(maxsize=1)
def local_engine():
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from search.catalog import Catalog
    from search.engine import SearchEngine
    from search.settings import load_config
    config = load_config(os.environ.get("RAG_CONFIG"), os.environ.get("RAG_PROFILE"))
    return SearchEngine(Catalog(config["repository"]), config["search"])


def retrieve(query, *, top_k=8):
    url = os.environ.get("RAG_SEARCH_URL")
    if not url:
        engine = local_engine()
        return engine.catalog.context(engine.best(query, top_k), top_k)
    timeout = float(os.environ.get("RAG_SEARCH_TIMEOUT", "600"))
    request = Request(url.rstrip("/") + "/retrieve", headers={"Content-Type": "application/json"},
                      data=json.dumps({"query": query, "top_k": top_k}, ensure_ascii=False).encode("utf-8"))
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        try:
            details = json.loads(exc.read()).get("error", str(exc))
        except ValueError:
            details = str(exc)
        raise RuntimeError("Ошибка поиска. " + details) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("Локальный поиск недоступен. Запусти прототип через run_rag.py.") from exc
    if not isinstance(result, dict) or not isinstance(result.get("hits"), list):
        raise ValueError("Поиск вернул неверный формат контекста.")
    return result
