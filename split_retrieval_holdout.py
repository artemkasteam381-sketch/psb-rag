"""Отбирает тестовые вопросы по целым документам и очищает обучающий датасет."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical(text):
    return " ".join(text.casefold().replace("ё", "е").split()).rstrip("?.! ")


def candidate_splits(questions_by_document, target, exact):
    document_ids = sorted(questions_by_document)
    Random(42).shuffle(document_ids)

    # Для каждого числа вопросов сохраняем вариант с наибольшим числом документов.
    selections = {0: ()}
    for document_id in document_ids:
        count = len(questions_by_document[document_id])
        for previous_count, previous in list(selections.items()):
            new_count = previous_count + count
            selection = (*previous, document_id)
            if len(selection) > len(selections.get(new_count, ())):
                selections[new_count] = selection

    counts = [count for count in selections if count and (not exact or count >= target)]
    for count in sorted(counts, key=lambda count: (abs(count - target), -len(selections[count]), count)):
        yield selections[count]


def used_point_ids(row):
    return {row["positive_id"], row["easy_negative_id"],
            *row["hard_negative_ids"], *row.get("other_positive_ids", [])}


def split_dataset(points, questions, samples, target, *, exact=False):
    points_by_id = {point["point_id"]: point for point in points}
    questions_by_document = defaultdict(list)
    seen = set()
    for question in questions:
        point_id = question["point_id"]
        key = (canonical(question["query"]), point_id)
        if key not in seen:
            document_id = points_by_id[point_id]["document_id"]
            questions_by_document[document_id].append(question)
            seen.add(key)

    sample_data = []
    for row in samples:
        point_ids = used_point_ids(row)
        unknown = point_ids - points_by_id.keys()
        if unknown:
            raise ValueError(f"Неизвестные ID в обучающем датасете: {sorted(unknown)}")
        sample_data.append((row, point_ids, canonical(row["query"])))

    point_texts = {point_id: canonical(point["text"]) for point_id, point in points_by_id.items()}
    for test_documents in candidate_splits(questions_by_document, target, exact):
        document_ids = set(test_documents)
        test = [question for document_id in sorted(document_ids)
                for question in questions_by_document[document_id]]
        test_queries = {canonical(question["query"]) for question in test}
        excluded_ids = {point_id for point_id, point in points_by_id.items()
                        if point["document_id"] in document_ids}
        excluded_texts = {point_texts[point_id] for point_id in excluded_ids} - {""}
        excluded_ids.update(point_id for point_id, text in point_texts.items() if text in excluded_texts)

        train = [row for row, point_ids, query in sample_data
                 if not point_ids & excluded_ids and query not in test_queries]
        if train:
            if exact and len(test) > target:
                indices = sorted(Random(42).sample(range(len(test)), target))
                test = [test[index] for index in indices]
            return train, test, sorted(document_ids)

    if exact:
        raise ValueError(f"Не получилось отложить ровно {target} вопросов и сохранить обучающие примеры.")
    raise ValueError("Не получилось оставить одновременно тестовые вопросы и обучающие примеры.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", type=Path, default=Path("parsed"))
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--exact", action="store_true", help="Сохранить ровно --test-size тестовых вопросов.")
    args = parser.parse_args()
    if args.test_size < 1:
        parser.error("--test-size должен быть положительным")

    folder = args.parsed_dir
    points = read_jsonl(folder / "generation_points.jsonl")
    questions = read_jsonl(folder / "questions_v2_clean.jsonl")
    samples = read_jsonl(folder / "negative_samples_merged.jsonl")
    train, test, test_documents = split_dataset(points, questions, samples, args.test_size, exact=args.exact)

    write_jsonl(folder / "negative_samples_train.jsonl", train)
    write_jsonl(folder / "questions_v2_test.jsonl", test)
    (folder / "test_documents.json").write_text(
        json.dumps(test_documents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Тест: {len(test)} вопросов по {len(test_documents)} документам.")
    print(f"Train: {len(train)} примеров из {len(samples)} после исключения пересечений.")


if __name__ == "__main__":
    main()
