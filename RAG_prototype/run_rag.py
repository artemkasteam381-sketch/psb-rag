"""Единая точка входа прототипа. check, search и chat через A–F."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from search.catalog import Catalog, read_jsonl
from search.settings import ROOT, load_config


def ollama(config):
    sys.path.insert(0, str(ROOT / "block B"))
    from ollama_client import OllamaClient, Settings
    return OllamaClient(Settings(model=config["ollama_model"], base_url=config["ollama_url"], timeout=config["timeout"]))


def check(config, catalog):
    from search.engine import EMBEDDERS, load_vectors
    dimensions = {name: list(load_vectors(catalog, name).shape) for name in EMBEDDERS}
    questions = read_jsonl(Path(config["repository"]) / "parsed/questions_v2_clean.jsonl")
    unknown = [q.get("point_id") for q in questions if q.get("point_id") not in catalog.by_point]
    if unknown:
        raise ValueError("В банке вопросов есть неизвестные point IDs.")
    modules = ["numpy", "rank_bm25", "pymorphy3"]
    if config["search"]["mode"] == "hybrid":
        modules.extend(["torch", "transformers", "sentence_transformers", "accelerate"])
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    try:
        status = ollama(config).check()
    except RuntimeError as exc:
        status = {"installed": False, "error": str(exc)}
    report = dict(catalog.summary, profile=config["profile"], embedding_matrices=dimensions,
                  evaluation_questions=len(questions), missing_python_packages=missing, ollama=status)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not missing and status["installed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "search", "chat"), nargs="?", default="chat")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--profile", choices=("compact", "original", "bm25"))
    parser.add_argument("--question", help="Один вопрос. Без него chat открывает интерактивный диалог")
    parser.add_argument("--model", help="Имя установленной модели Ollama")
    parser.add_argument("--judge-model", help="Имя модели проверки E")
    parser.add_argument("--base-url", help="Адрес Ollama")
    parser.add_argument("--num-ctx", type=int, help="Окно D и рецензента E")
    parser.add_argument("--conversation")
    parser.add_argument("--offline", action="store_true", help="Использовать локально сохранённые веса поиска")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.profile)
    for name, value in (("ollama_model", args.model), ("ollama_url", args.base_url)):
        if value is not None:
            config[name] = value
    if args.offline:
        config["search"]["local_files_only"] = True
    if args.num_ctx is not None:
        config["generator_num_ctx"] = config["judge_num_ctx"] = args.num_ctx
    catalog = Catalog(config["repository"])
    if args.command == "check":
        return check(config, catalog)
    from search.engine import SearchEngine
    engine = SearchEngine(catalog, config["search"])
    if args.command == "search":
        question = args.question or input("Вопрос для поиска: ")
        result = engine.best(question, config["top_k"])
        result["context"] = catalog.context(result, config["top_k"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.json and args.question is None:
        parser.error("Для --json передай один вопрос через --question.")
    status = ollama(config).check()
    if not status["installed"]:
        names = ", ".join(m.get("name", "?") for m in status["models"])
        raise ValueError(f"В Ollama не найдена модель {config['ollama_model']}. Доступны {names}. Укажи --model.")
    if not args.json:
        print("Поиск", config["profile"], "• генератор", config["ollama_model"], flush=True)
    # Модели загружаются до запроса C и остаются в этом процессе на всю сессию.
    engine.warmup()
    from search.service import serve
    with serve(engine, config["data_dir"]) as url:
        command = [sys.executable, str(ROOT / "block F/app.py"), "--retriever", str(ROOT / "search_adapter.py") + ":retrieve",
                   "--model", config["ollama_model"], "--base-url", config["ollama_url"],
                   "--timeout", str(config["timeout"]), "--db", str(Path(config["data_dir"]) / "chat.sqlite3"),
                   "--data-dir", str(Path(config["data_dir"]) / "final"),
                   "--e-data-dir", str(Path(config["data_dir"]) / "verification"),
                   "--num-ctx", str(config["generator_num_ctx"]), "--num-predict", str(config["generator_num_predict"]),
                   "--b-num-ctx", str(config["b_num_ctx"]), "--judge-num-ctx", str(config["judge_num_ctx"]),
                   "--judge-num-predict", str(config["judge_num_predict"]),
                   "--top-k", str(config["top_k"]), "--max-fragments", str(config["max_fragments"])]
        for flag, value in (("--question", args.question), ("--conversation", args.conversation), ("--judge-model", args.judge_model)):
            if value is not None:
                command.extend([flag, value])
        for flag, enabled in (("--json", args.json), ("--no-repair", args.no_repair), ("--no-history", args.no_history)):
            if enabled:
                command.append(flag)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", RAG_SEARCH_URL=url,
                   RAG_SEARCH_TIMEOUT=str(config["timeout"]))
        return subprocess.run(command, env=env).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print("Ошибка запуска RAG.", exc, file=sys.stderr)
        raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        print("\nРабота завершена.", file=sys.stderr)
        raise SystemExit(130)
