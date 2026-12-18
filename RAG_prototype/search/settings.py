"""Настройки профилей и переносимые пути относительно rag_config.json."""

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "mode": "hybrid", "embedding": "qwen3_4b", "reranker": "Qwen/Qwen3-Reranker-8B",
    "embedding_device": "cpu", "reranker_device": "cpu", "dtype": "auto",
    "embedding_max_tokens": 2048, "reranker_max_tokens": 8192, "reranker_batch_size": 1,
    "candidates": 30, "rrf_k": 60, "dense_weight": 0.8, "bm25_weight": 0.2,
    "local_files_only": False,
}


def load_config(path=None, profile=None):
    path = Path(path or ROOT / "rag_config.json").resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    selected = profile or config["default_profile"]
    if selected not in config["profiles"]:
        raise ValueError("Неизвестный профиль поиска. " + selected)
    config["search"] = dict(DEFAULTS, **config.get("search_defaults", {}))
    config["search"].update(config["profiles"][selected])
    search = config["search"]
    if search["mode"] not in ("hybrid", "bm25") or search["embedding"] not in ("qwen3_4b", "qwen3_06b", "bge_m3"):
        raise ValueError("Неверный режим поиска или имя набора эмбеддингов.")
    for name in ("embedding_max_tokens", "reranker_max_tokens", "reranker_batch_size", "candidates", "rrf_k"):
        if type(search[name]) is not int or search[name] < 1:
            raise ValueError("Нужен положительный целочисленный параметр " + name)
    if search["reranker_max_tokens"] < 512 or search["candidates"] > 100:
        raise ValueError("Нужно reranker_max_tokens >= 512 и candidates <= 100.")
    for name in ("dense_weight", "bm25_weight"):
        if not isinstance(search[name], (int, float)) or not math.isfinite(search[name]) or search[name] < 0:
            raise ValueError("Неверный вес RRF. " + name)
    if search["dense_weight"] + search["bm25_weight"] <= 0:
        raise ValueError("Сумма весов RRF должна быть положительной.")
    if search["dtype"] not in ("auto", "float32", "float16", "bfloat16"):
        raise ValueError("dtype должен быть auto, float32, float16 или bfloat16.")
    for key in ("embedding_device", "reranker_device"):
        if not isinstance(search[key], str) or not search[key]:
            raise ValueError("Не задано устройство модели. " + key)
    if search["mode"] == "bm25" and search["reranker"] is not None:
        raise ValueError("Профиль bm25 должен содержать reranker=null.")
    for name in ("repository", "data_dir"):
        value = Path(config[name])
        config[name] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    for name in ("embedding_path", "reranker_path"):
        if search.get(name):
            value = Path(search[name])
            search[name] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    config.update(profile=selected, config_file=str(path))
    return config
