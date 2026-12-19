"""Сравнение готового baseline Qwen 4B, гибридного поиска и реранкера."""

import argparse
import csv
import gc
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np


MODEL_ID = "Qwen/Qwen3-Embedding-4B"
QUERY_PROMPT = (
    "Instruct: Given a question about a legal or internal document, "
    "retrieve the most relevant passage that contains information "
    "needed to answer the question.\n"
    "Query: "
)
PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = (
    "Ответь yes, если этот пункт применим к ситуации из вопроса "
    "и помогает ответить хотя бы на одну его часть. "
    "Проверь, к кому относится правило, при каких условиях оно действует "
    "и в каком порядке происходят события. "
    "Ответь no, если условие пункта противоречит фактам из вопроса "
    "или пункт относится к другой ситуации."
)
LEXICAL_PATTERN = re.compile(r"\d+(?:[.,]\d+)+|[a-zа-я0-9]+(?:[-/][a-zа-я0-9]+)*")
CANDIDATES = 30
CUTOFFS = (1, 3, 5, 8, 10, 30)
STAGES = ("Dense", "Dense + BM25 (RRF)", "Dense + BM25 (RRF) + Reranker")
RANK_COLUMNS = ("dense_rank", "hybrid_rank", "rerank_rank")


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path.name}, строка {line_number}: {error.msg}") from error


def find_root(explicit_root):
    if explicit_root is not None:
        return explicit_root.resolve()
    for folder in (Path.cwd(), *Path(__file__).resolve().parents):
        if (folder / "parsed" / "generation_points.jsonl").is_file():
            return folder
    raise FileNotFoundError("Не нашёл parsed/generation_points.jsonl. Укажи --project-dir.")


def read_baseline(path, questions):
    ranks = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            index = int(row["question_index"])
            if index in ranks or not 0 <= index < len(questions):
                raise ValueError(f"Некорректный question_index в {path.name}: {index}")
            question = questions[index]
            rank = int(row["rank"])
            if row["query"] != question["query"] or row["target_point_id"] != question["point_id"]:
                raise ValueError(f"{path.name} и JSONL вопросов расходятся на индексе {index}.")
            if rank < 1:
                raise ValueError(f"Некорректный ранг в {path.name}: {rank}")
            ranks[index] = rank

    if len(ranks) != len(questions):
        raise ValueError(
            f"{path.name} содержит {len(ranks)} из {len(questions)} вопросов. "
            "Для сравнения нужен baseline по всей этой разметке."
        )
    return ranks


def load_corpus(points_path, vectors_path):
    points = {}
    for point in read_jsonl(points_path):
        point_id = point["point_id"]
        if point_id in points:
            raise ValueError(f"Повтор point_id в корпусе: {point_id}")
        points[point_id] = point

    ids, vectors, seen = [], [], set()
    for row in read_jsonl(vectors_path):
        point_id = row["point_id"]
        if point_id in seen:
            raise ValueError(f"Повтор point_id в эмбеддингах: {point_id}")
        seen.add(point_id)
        ids.append(point_id)
        vectors.append(row["embedding"])

    if not ids or seen != points.keys():
        raise ValueError("ID в generation_points.jsonl и qwen3_4b.jsonl не совпадают.")
    rows = [points[point_id] for point_id in ids]
    matrix = np.asarray(vectors, dtype=np.float32)
    return rows, {point_id: index for index, point_id in enumerate(ids)}, normalize(matrix)


def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Во входных эмбеддингах найден нулевой или некорректный вектор.")
    return vectors / norms


def load_query_vectors(path, questions, selected):
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет готовых эмбеддингов вопросов: {path}. "
            "Нужен кэш того прогона, из которого взят qwen3_4b_results.csv."
        )
    wanted = set(selected)
    result = {}
    for record in read_jsonl(path):
        index = record.get("question_index")
        if type(index) is not int or index not in wanted:
            continue
        question = questions[index]
        if (
            record.get("model_id") == MODEL_ID
            and record.get("prompt") == QUERY_PROMPT
            and record.get("query") == question["query"]
            and record.get("point_id") == question["point_id"]
        ):
            vector = np.asarray(record["embedding"], dtype=np.float32)
            norm = np.linalg.norm(vector)
            if vector.ndim != 1 or not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Некорректный эмбеддинг вопроса {index}.")
            result[index] = vector / norm
    missing = wanted - result.keys()
    if missing:
        first_missing = sorted(missing)[:5]
        raise ValueError(
            f"В {path.name} не хватает {len(missing)} совместимых эмбеддингов. "
            f"Первые индексы: {first_missing}. Проверь разметку и промпт старого прогона."
        )
    return result


def build_bm25(points):
    import pymorphy3
    from rank_bm25 import BM25Okapi

    morph = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=100_000)
    def lemmatize(token):
        if re.fullmatch(r"[а-я]+", token):
            return morph.parse(token)[0].normal_form.replace("ё", "е")
        return token

    def tokenize(text):
        tokens = LEXICAL_PATTERN.findall(text.lower().replace("ё", "е"))
        return [lemmatize(token) for token in tokens]

    documents = [tokenize((point.get("reference") or "") + "\n" + point["text"]) for point in points]
    return BM25Okapi(documents), tokenize


def fuse_ranks(dense, lexical):
    scores = {}
    for ranking, weight in ((dense, 0.8), (lexical, 0.2)):
        for rank, index in enumerate(ranking, start=1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + weight / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:CANDIDATES]


def rank_of(ranking, target):
    return next((rank for rank, index in enumerate(ranking, 1) if index == target), 0)


def prepare_trials(questions, selected, baseline, points, point_indices, doc_matrix, query_vectors,
                   dense_candidates=CANDIDATES):
    bm25, tokenize = build_bm25(points)
    trials = []
    for index in selected:
        question = questions[index]
        target = point_indices[question["point_id"]]
        query_vector = query_vectors[index]
        if query_vector.shape != (doc_matrix.shape[1],):
            raise ValueError(f"Размерность вектора вопроса {index} не совпадает с корпусом.")

        scores = doc_matrix @ query_vector
        dense_order = np.argsort(-scores, kind="stable")
        # Проверяем соответствие старого отчёта сохранённым векторам.
        dense_rank = rank_of(dense_order, target)
        if dense_rank != baseline[index]:
            raise ValueError(
                f"Вопрос {index}: CSV дал ранг {baseline[index]}, текущие векторы дали {dense_rank}. "
                "Проверь, что корпус, CSV и кэш вопросов взяты из одного прогона."
            )

        bm25_scores = bm25.get_scores(tokenize(question["query"]))
        bm25_order = bm25_scores.argsort()[::-1][:CANDIDATES]
        candidates = fuse_ranks(dense_order[:dense_candidates], bm25_order)
        trials.append({
            "question_index": index,
            "query": question["query"],
            "target_point_id": question["point_id"],
            "dense_rank": baseline[index],
            "hybrid_rank": rank_of(candidates, target),
            "candidate_ids": candidates,
        })
    return trials


class QwenReranker:
    def __init__(self, model_id, device, max_length, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        if self.no_id is None or self.yes_id is None or self.no_id == self.yes_id:
            raise ValueError("Не удалось определить отдельные токены yes и no.")
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.body_limit = max_length - len(self.prefix) - len(self.suffix)
        if self.body_limit <= 0:
            raise ValueError("--max-length слишком мал для шаблона реранкера.")

    def sort(self, query, candidates, points):
        scores = []
        for start in range(0, len(candidates), self.batch_size):
            group = candidates[start:start + self.batch_size]
            prompts = []
            for index in group:
                point = points[index]
                document = (point.get("reference") or "") + " " + point["text"]
                prompts.append(f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}")
            encoded = self.tokenizer(
                prompts, add_special_tokens=False, truncation=True, max_length=self.body_limit,
            )
            ids = [self.prefix + body + self.suffix for body in encoded["input_ids"]]
            inputs = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            inputs = inputs.to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
                yes_no = logits[:, [self.no_id, self.yes_id]].float()
                scores.extend(yes_no.softmax(dim=1)[:, 1].cpu().tolist())
        if not np.isfinite(scores).all():
            raise ValueError("Реранкер вернул некорректные оценки.")
        positions = np.argsort(-np.asarray(scores), kind="stable")
        return [candidates[position] for position in positions]


def checkpoint_key(files, settings):
    from importlib.metadata import version

    digest = hashlib.sha256()
    for path in [Path(__file__), *files]:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for name in ("numpy", "torch", "transformers", "pymorphy3", "rank-bm25"):
        digest.update(version(name).encode())
    return digest.hexdigest()


def run_reranker(trials, points, indices, args, device, output, run_id):
    model_id = f"Qwen/Qwen3-Reranker-{args.reranker}"
    started = perf_counter()
    with closing(sqlite3.connect(output / "checkpoint.sqlite3")) as db:
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS reranks (
                    run_id TEXT, question_index INTEGER, ranking TEXT,
                    PRIMARY KEY (run_id, question_index)
                )
            """)
        cached = dict(db.execute(
            "SELECT question_index, ranking FROM reranks WHERE run_id = ?", (run_id,)
        ))
        needed = [row for row in trials if row["question_index"] not in cached]
        if needed:
            print(f"Загружаю {model_id} на {device}. Осталось запросов: {len(needed)}.", flush=True)
            reranker = QwenReranker(model_id, device, args.max_length, args.rerank_batch)
            for completed, row in enumerate(needed, start=1):
                index = row["question_index"]
                ranking = reranker.sort(row["query"], row["candidate_ids"], points)
                with db:
                    db.execute("INSERT OR REPLACE INTO reranks VALUES (?, ?, ?)",
                               (run_id, index, json.dumps(ranking)))
                cached[index] = ranking
                if completed == 1 or completed % 10 == 0 or completed == len(needed):
                    elapsed = perf_counter() - started
                    print(f"Реранкер: {completed}/{len(needed)} новых, {elapsed / 60:.1f} мин.", flush=True)
            del reranker
            gc.collect()

    for row in trials:
        ranking = cached[row["question_index"]]
        if isinstance(ranking, str):
            ranking = json.loads(ranking)
        row["rerank_rank"] = rank_of(ranking, indices[row["target_point_id"]])
        row["hybrid_top8"] = [points[i]["point_id"] for i in row.pop("candidate_ids")[:8]]
        row["rerank_top8"] = [points[i]["point_id"] for i in ranking[:8]]


def hit(ranks, k):
    return (ranks > 0) & (ranks <= k)


def metrics(ranks):
    result = {f"Recall@{k}": float(hit(ranks, k).mean()) for k in CUTOFFS}
    safe_ranks = np.maximum(1, ranks)
    result["MRR@10"] = float(np.where(hit(ranks, 10), 1 / safe_ranks, 0).mean())
    result["nDCG@10"] = float(np.where(hit(ranks, 10), 1 / np.log2(safe_ranks + 1), 0).mean())
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(output, trials):
    ranks = [np.asarray([row[column] for row in trials]) for column in RANK_COLUMNS]
    values = [metrics(stage_ranks) for stage_ranks in ranks]
    summary = [{"stage": stage, "questions": len(trials), **stage_values}
               for stage, stage_values in zip(STAGES, values)]
    write_csv(output / "summary.csv", summary)

    comparisons = [(0, 1, "Добавили BM25 + RRF"), (1, 2, "Добавили реранкер"), (0, 2, "Полный прирост")]
    deltas = []
    for before, after, change in comparisons:
        for k in CUTOFFS:
            earlier = hit(ranks[before], k)
            later = hit(ranks[after], k)
            metric = f"Recall@{k}"
            deltas.append({
                "change": change, "metric": metric,
                "before": values[before][metric], "after": values[after][metric],
                "delta_pp": round(100 * (later.mean() - earlier.mean()), 6),
                "gained": int((~earlier & later).sum()), "lost": int((earlier & ~later).sum()),
            })
    write_csv(output / "deltas.csv", deltas)
    write_csv(output / "per_query.csv", [
        {**row, "hybrid_top8": json.dumps(row["hybrid_top8"], ensure_ascii=False),
         "rerank_top8": json.dumps(row["rerank_top8"], ensure_ascii=False)}
        for row in trials
    ])
    print(f"\nВопросов в сравнении: {len(trials)}")
    for row in summary:
        print(f"{row['stage']}: R@1 {row['Recall@1']:.2%} | R@5 {row['Recall@5']:.2%} "
              f"| R@8 {row['Recall@8']:.2%} | R@30 {row['Recall@30']:.2%} | MRR@10 {row['MRR@10']:.4f}")
    for row in deltas:
        if row["metric"] in ("Recall@5", "Recall@8"):
            print(f"{row['change']}, {row['metric']}: {row['delta_pp']:+.2f} п.п. "
                  f"(найдено новых {row['gained']}, потеряно {row['lost']})")
    assert summary[1]["Recall@30"] == summary[2]["Recall@30"]
    print(f"\nОтчёты: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--questions", type=Path, help="По умолчанию parsed/questions_v2_clean.jsonl.")
    parser.add_argument("--limit", type=int, help="Случайная подвыборка с фиксированным seed.")
    parser.add_argument("--reranker", choices=["8B", "4B", "0.6B"], default="8B")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--rerank-batch", type=int, default=1)
    parser.add_argument("--dense-candidates", type=int, choices=range(1, CANDIDATES + 1),
                        metavar="1..30", default=CANDIDATES,
                        help="Сколько кандидатов Qwen передать в RRF. По умолчанию 30.")
    parser.add_argument("--max-length", type=int, default=8192,
                        help="Лимит токенов на пару. При снижении длинные фрагменты обрезаются.")
    args = parser.parse_args()
    if args.rerank_batch < 1 or args.max_length < 128 or (args.limit is not None and args.limit < 1):
        parser.error("--limit и --rerank-batch должны быть положительными, --max-length не меньше 128.")

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA/ROCm недоступна в текущем окружении.")
    root = find_root(args.project_dir)
    parsed = root / "parsed"
    evaluation = parsed / "evaluation"
    points_path = parsed / "generation_points.jsonl"
    question_path = args.questions or parsed / "questions_v2_clean.jsonl"
    corpus_vectors = parsed / "embeddings" / "qwen3_4b.jsonl"
    query_cache = evaluation / "query_embeddings" / "qwen3_4b.jsonl"
    baseline_path = evaluation / "qwen3_4b_results.csv"

    questions = list(read_jsonl(question_path))
    if not questions:
        raise ValueError("Файл вопросов пуст.")
    baseline = read_baseline(baseline_path, questions)
    count = min(args.limit or len(questions), len(questions))
    selected = list(range(len(questions)))
    if count < len(questions):
        selected = sorted(np.random.default_rng(42).choice(len(questions), count, replace=False).tolist())
    points, indices, doc_matrix = load_corpus(points_path, corpus_vectors)
    query_vectors = load_query_vectors(query_cache, questions, selected)
    print(f"Проверяю совпадение с готовым baseline и собираю топ-30 RRF для {count} вопросов.", flush=True)
    trials = prepare_trials(
        questions, selected, baseline, points, indices, doc_matrix, query_vectors, args.dense_candidates,
    )

    output = evaluation / "hybrid_reranker"
    output.mkdir(parents=True, exist_ok=True)
    settings = [args.reranker, device, args.rerank_batch, args.max_length, args.dense_candidates]
    run_id = checkpoint_key([points_path, question_path, corpus_vectors, query_cache, baseline_path], settings)
    subset = "full" if count == len(questions) else f"sample_{count}"
    reports = output / f"{args.reranker.lower()}_dense{args.dense_candidates}_{subset}"
    reports.mkdir(exist_ok=True)
    run_reranker(trials, points, indices, args, device, output, run_id)
    write_reports(reports, trials)


if __name__ == "__main__":
    main()
