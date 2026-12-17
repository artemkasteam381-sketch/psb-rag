
import gc
import json
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer


# =====================================================
# НАСТРОЙКИ
# =====================================================

PROJECT_DIR = Path(r"C:\My_projects\psb")

QUESTIONS_FILE = PROJECT_DIR / "parsed" / "questions_v2_clean.jsonl"
POINTS_FILE = PROJECT_DIR / "parsed" / "generation_points.jsonl"

EMBEDDINGS_DIR = PROJECT_DIR / "parsed" / "embeddings"

EVAL_DIR = PROJECT_DIR / "parsed" / "evaluation"
QUERY_EMBEDDINGS_DIR = EVAL_DIR / "query_embeddings"

EVAL_DIR.mkdir(parents=True, exist_ok=True)
QUERY_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_SEQ_LENGTH = 2048

QUERY_PROMPT = (
    "Instruct: Given a question about a legal or internal document, "
    "retrieve the most relevant passage that contains information "
    "needed to answer the question.\n"
    "Query: "
)


# =====================================================
# МОДЕЛИ
# =====================================================

MODELS = [
    {
        "name": "bge_m3",
        "model_id": "BAAI/bge-m3",
        "batch_size": 8,
        "prompt": None,
    },
    {
        "name": "qwen3_06b",
        "model_id": "Qwen/Qwen3-Embedding-0.6B",
        "batch_size": 4,
        "prompt": QUERY_PROMPT,
    },
    {
        "name": "qwen3_4b",
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "batch_size": 1,
        "prompt": QUERY_PROMPT,
    },
]


# =====================================================
# ЗАГРУЗКА JSONL
# =====================================================

def load_jsonl(path):

    with open(path, encoding="utf-8-sig") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


questions = load_jsonl(QUESTIONS_FILE)
points = load_jsonl(POINTS_FILE)

print("=" * 60)
print("ИСХОДНЫЕ ДАННЫЕ")
print("=" * 60)

print("Вопросов:", len(questions))
print("Пунктов:", len(points))
print("Устройство:", DEVICE)


# Проверяем вопросы

for i, question in enumerate(questions):

    if not isinstance(question.get("query"), str):
        raise ValueError(f"Некорректный query: строка {i}")

    if not isinstance(question.get("point_id"), str):
        raise ValueError(f"Некорректный point_id: строка {i}")


# Информация о документах для последующего анализа

point_metadata = {
    point["point_id"]: {
        "reference": point.get("reference", ""),
        "text": point.get("text", "")
    }
    for point in points
}


# =====================================================
# НОРМАЛИЗАЦИЯ
# =====================================================

def normalize(matrix):

    matrix = np.asarray(matrix, dtype=np.float32)

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Обнаружен нулевой эмбеддинг")

    return matrix / norms


# =====================================================
# ЗАГРУЗКА ЭМБЕДДИНГОВ ДОКУМЕНТОВ
# =====================================================

def load_document_embeddings(path):

    records = load_jsonl(path)

    ids = []
    vectors = []
    seen = set()

    for record in records:

        point_id = record["point_id"]

        if point_id in seen:
            raise ValueError(f"Дублирующийся point_id: {point_id}")

        seen.add(point_id)

        ids.append(point_id)
        vectors.append(record["embedding"])

    matrix = normalize(vectors)

    print(
        f"Загружено эмбеддингов документов: {len(ids)}, "
        f"размерность: {matrix.shape[1]}"
    )

    return ids, matrix


# =====================================================
# КЭШ ЭМБЕДДИНГОВ ВОПРОСОВ
# =====================================================

def load_query_cache(path, config):

    cache = {}

    if not path.exists():
        return cache

    for record in load_jsonl(path):

        index = record.get("question_index")

        if not isinstance(index, int):
            continue

        if not 0 <= index < len(questions):
            continue

        question = questions[index]

        if record.get("model_id") != config["model_id"]:
            continue

        if record.get("prompt") != config["prompt"]:
            continue

        if record.get("query") != question["query"]:
            continue

        if record.get("point_id") != question["point_id"]:
            continue

        cache[index] = np.asarray(
            record["embedding"],
            dtype=np.float32
        )

    return cache


# =====================================================
# ГЕНЕРАЦИЯ ЭМБЕДДИНГОВ ВОПРОСОВ
# =====================================================

def generate_query_embeddings(config):

    name = config["name"]

    cache_file = QUERY_EMBEDDINGS_DIR / f"{name}.jsonl"

    cache = load_query_cache(cache_file, config)

    missing = [
        i
        for i in range(len(questions))
        if i not in cache
    ]

    print(f"\n[{name}] Уже готово: {len(cache)}")
    print(f"[{name}] Осталось: {len(missing)}")

    if not missing:
        return cache

    print(f"[{name}] Загружаю модель...", flush=True)

    model = SentenceTransformer(
        config["model_id"],
        device=DEVICE
    )

    model.max_seq_length = MAX_SEQ_LENGTH
    model.eval()

    try:

        with open(cache_file, "a", encoding="utf-8") as file:

            batch_size = config["batch_size"]

            for start in range(0, len(missing), batch_size):

                indices = missing[start:start + batch_size]

                batch_queries = [
                    questions[i]["query"]
                    for i in indices
                ]

                encode_kwargs = {}

                if config["prompt"] is not None:
                    encode_kwargs["prompt"] = config["prompt"]

                embeddings = model.encode(
                    batch_queries,
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    **encode_kwargs
                )

                embeddings = np.asarray(
                    embeddings,
                    dtype=np.float32
                )

                for index, embedding in zip(indices, embeddings):

                    question = questions[index]

                    record = {
                        "question_index": index,
                        "query": question["query"],
                        "point_id": question["point_id"],
                        "model_id": config["model_id"],
                        "prompt": config["prompt"],
                        "embedding": embedding.tolist()
                    }

                    file.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                file.flush()

                print(
                    f"[{name}] "
                    f"{len(cache) + min(start + batch_size, len(missing))}"
                    f"/{len(questions)}",
                    flush=True
                )

                # Освобождаем промежуточную память
                del embeddings

        # Перечитываем кэш
        cache = load_query_cache(cache_file, config)

        if len(cache) != len(questions):
            raise RuntimeError(
                f"Получено только {len(cache)} из "
                f"{len(questions)} эмбеддингов"
            )

        return cache

    finally:

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =====================================================
# МЕТРИКИ
# =====================================================

def calculate_metrics(ranks):

    ranks = np.asarray(ranks, dtype=np.int32)

    result = {
        "queries": len(ranks),

        "Recall@1": np.mean(ranks <= 1),
        "Recall@3": np.mean(ranks <= 3),
        "Recall@5": np.mean(ranks <= 5),
        "Recall@10": np.mean(ranks <= 10),

        "MRR": np.mean(1 / ranks),

        "MRR@10": np.mean(
            np.where(ranks <= 10, 1 / ranks, 0)
        ),

        "nDCG@10": np.mean(
            np.where(
                ranks <= 10,
                1 / np.log2(ranks + 1),
                0
            )
        ),

        "Mean Rank": np.mean(ranks),
        "Median Rank": np.median(ranks),
    }

    return result


# =====================================================
# ОЦЕНКА ОДНОЙ МОДЕЛИ
# =====================================================

def evaluate_model(config):

    name = config["name"]

    print("\n" + "=" * 60)
    print("ОЦЕНКА:", name)
    print("=" * 60)

    started = perf_counter()

    # Загружаем эмбеддинги документов

    document_file = EMBEDDINGS_DIR / f"{name}.jsonl"

    doc_ids, doc_matrix = load_document_embeddings(
        document_file
    )

    doc_index = {
        point_id: i
        for i, point_id in enumerate(doc_ids)
    }

    # Получаем эмбеддинги вопросов

    query_cache = generate_query_embeddings(config)

    detailed_results = []
    ranks = []

    missing_targets = 0

    # =================================================
    # ПОИСК ПО ВСЕЙ БАЗЕ
    # =================================================

    for question_index, question in enumerate(questions):

        target_id = question["point_id"]

        if target_id not in doc_index:
            missing_targets += 1
            continue

        query_vector = query_cache[question_index]

        query_vector = query_vector / np.linalg.norm(
            query_vector
        )

        # Косинусная близость всех документов
        # с текущим вопросом

        scores = doc_matrix @ query_vector

        # Сортируем по убыванию близости

        ranking = np.argsort(-scores, kind="stable")

        # Ищем позицию правильного документа

        target_index = doc_index[target_id]

        rank = int(
            np.where(ranking == target_index)[0][0] + 1
        )

        ranks.append(rank)

        # Сохраняем первые 10 результатов

        top_results = []

        for index in ranking[:10]:

            point_id = doc_ids[index]

            top_results.append({
                "point_id": point_id,
                "score": round(float(scores[index]), 6),
                "reference": point_metadata.get(
                    point_id, {}
                ).get("reference", "")
            })

        target_meta = point_metadata.get(target_id, {})

        top1_id = doc_ids[ranking[0]]
        top1_meta = point_metadata.get(top1_id, {})

        detailed_results.append({

            "question_index": question_index,

            "query": question["query"],

            "target_point_id": target_id,

            "target_reference": target_meta.get("reference", ""),

            "rank": rank,

            "target_score": float(scores[target_index]),

            "top1_point_id": top1_id,

            "top1_reference": top1_meta.get("reference", ""),

            "top1_score": float(scores[ranking[0]]),

            "top10": json.dumps(
                top_results,
                ensure_ascii=False
            )
        })

    # =================================================
    # СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # =================================================

    detailed_file = EVAL_DIR / f"{name}_results.csv"

    if detailed_results:

        with open(
            detailed_file,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=detailed_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(detailed_results)

    # Отдельно сохраняем ошибки: правильный документ
    # не попал в первые 10

    errors = [
        row
        for row in detailed_results
        if row["rank"] > 10
    ]

    if errors:

        error_file = EVAL_DIR / f"{name}_errors.csv"

        with open(
            error_file,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=errors[0].keys()
            )

            writer.writeheader()
            writer.writerows(errors)

    # =================================================
    # СТАТИСТИКА
    # =================================================

    metrics = calculate_metrics(ranks)

    metrics["missing_targets"] = missing_targets
    metrics["model"] = name

    elapsed = perf_counter() - started

    print("\nРЕЗУЛЬТАТЫ:", name)

    for metric, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print(f"Время: {elapsed / 60:.2f} мин.")

    return {
        "name": name,
        "metrics": metrics,
        "ranks": np.asarray(ranks),
        "results": detailed_results
    }


# =====================================================
# ЗАПУСК ВСЕХ МОДЕЛЕЙ
# =====================================================

all_results = []

for config in MODELS:

    try:

        result = evaluate_model(config)

        all_results.append(result)

        # Сохраняем сводку после каждой модели,
        # чтобы не потерять предыдущие результаты

        summary_file = EVAL_DIR / "summary.csv"

        with open(
            summary_file,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=all_results[0]["metrics"].keys()
            )

            writer.writeheader()

            for item in all_results:
                writer.writerow(item["metrics"])

    except Exception as error:

        print(
            f"\nОШИБКА {config['name']}: {error}",
            flush=True
        )

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =====================================================
# ГРАФИКИ
# =====================================================

if all_results:

    # -----------------------------------------------
    # 1. Сравнение основных метрик
    # -----------------------------------------------

    metric_names = [
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "Recall@10",
        "MRR",
        "nDCG@10"
    ]

    x = np.arange(len(metric_names))

    width = 0.8 / len(all_results)

    plt.figure(figsize=(12, 6))

    for i, result in enumerate(all_results):

        values = [
            result["metrics"][metric]
            for metric in metric_names
        ]

        plt.bar(
            x + i * width,
            values,
            width,
            label=result["name"]
        )

    plt.xticks(
        x + width * (len(all_results) - 1) / 2,
        metric_names
    )

    plt.ylabel("Значение метрики")
    plt.title("Сравнение качества поиска")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EVAL_DIR / "metrics_comparison.png",
        dpi=200
    )

    plt.close()

    # -----------------------------------------------
    # 2. Recall@K от 1 до 20
    # -----------------------------------------------

    plt.figure(figsize=(10, 6))

    for result in all_results:

        ranks = result["ranks"]

        ks = np.arange(1, min(20, len(points)) + 1)

        recall_values = [
            np.mean(ranks <= k)
            for k in ks
        ]

        plt.plot(
            ks,
            recall_values,
            marker="o",
            label=result["name"]
        )

    plt.xlabel("K")
    plt.ylabel("Recall@K")
    plt.title("Зависимость Recall от размера выдачи")
    plt.xticks(range(1, 21))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        EVAL_DIR / "recall_curve.png",
        dpi=200
    )

    plt.close()

    # -----------------------------------------------
    # 3. Распределение позиций правильного документа
    # -----------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.boxplot(
        [result["ranks"] for result in all_results],
        labels=[result["name"] for result in all_results]
    )

    plt.ylabel("Позиция правильного документа")
    plt.title("Распределение рангов")
    plt.yscale("log")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EVAL_DIR / "rank_distribution.png",
        dpi=200
    )

    plt.close()


print("\n" + "=" * 60)
print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
print("=" * 60)

print("Результаты:", EVAL_DIR)