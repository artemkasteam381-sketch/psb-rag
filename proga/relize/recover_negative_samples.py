"""Добывает недостающие обучающие примеры через Qwen3-8B.

Положи рядом с generate_negative_samples.py.
prepare: Windows, исходный проект и чекпоинт GigaChat.
label: Colab с GPU, этот скрипт, исходный скрипт и файл из prepare.
merge: Windows, исходный JSONL и файл из label.
"""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import generate_negative_samples as gen


QWEN_MODEL = "Qwen/Qwen3-8B"


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return list(gen.read_jsonl(path))


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_atomic(path, content)


def prepare(args):
    root = gen.find_root(args.project_dir)
    parsed = root / "parsed"
    points_file = parsed / "generation_points.jsonl"
    vectors_file = parsed / "embeddings" / "bge_m3.jsonl"
    questions_file = args.questions or parsed / "questions_v2_clean.jsonl"
    query_cache = parsed / "evaluation" / "query_embeddings" / "bge_m3.jsonl"
    inputs = [points_file, vectors_file, questions_file]
    if query_cache.is_file():
        inputs.append(query_cache)

    train_ids = None
    if args.train_documents:
        values = json.loads(args.train_documents.read_text(encoding="utf-8-sig"))
        if not isinstance(values, list) or not values or not all(isinstance(item, str) for item in values):
            raise ValueError("--train-documents должен содержать непустой JSON-массив ID.")
        train_ids = set(values)
        inputs.append(args.train_documents)

    checkpoint = args.source.with_suffix(args.source.suffix + ".sqlite3").resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Не найден чекпоинт GigaChat: {checkpoint}")
    run_id = gen.fingerprint(inputs, args.scope, args.primary_model)
    with closing(sqlite3.connect(checkpoint.as_uri() + "?mode=ro", uri=True)) as db:
        exists = db.execute("SELECT 1 FROM samples WHERE run_id = ? LIMIT 1", (run_id,)).fetchone()
        if not exists:
            raise ValueError(
                "Этот чекпоинт относится к другим входным файлам или другой версии генератора. "
                "Запусти prepare в исходном проекте с тем же generate_negative_samples.py, "
                "--questions, --train-documents, --scope и --primary-model."
            )
        indices = [index for (index,) in db.execute(
            """SELECT question_index FROM samples
               WHERE run_id = ? AND example IS NULL AND reason LIKE '%finish_reason=blacklist%'
               ORDER BY question_index""", (run_id,),
        )]
    if not indices:
        print("В этом прогоне нет пропусков с blacklist.")
        return

    points, matrix, all_point_ids = gen.load_corpus(points_file, vectors_file, train_ids)
    questions, known_positives = gen.load_questions(questions_file, points, all_point_ids)
    if any(not 0 <= index < len(questions) for index in indices):
        raise ValueError("В чекпоинте есть индекс за пределами списка вопросов.")
    point_ids = list(points)
    text_keys = {pid: gen.canonical_text(point["text"]) for pid, point in points.items()}
    vectors = gen.embed_queries([questions[index][0] for index in indices], query_cache, matrix.shape[1])
    work = []
    used_points = set()
    for index in indices:
        query, positive_id = questions[index]
        hard, easy = gen.candidate_pools(
            query, positive_id, point_ids, text_keys, matrix, vectors[query],
            known_positives[gen.canonical_text(query)],
        )
        work.append({"question_index": index, "query": query, "positive_id": positive_id,
                     "hard": hard, "easy": easy})
        used_points.update([positive_id, *hard, *easy])
    bundle = {
        "source_run": run_id,
        "work": work,
        "points": {pid: {"text": points[pid]["text"], "reference": points[pid].get("reference")}
                   for pid in point_ids if pid in used_points},
    }
    write_atomic(args.bundle, json.dumps(bundle, ensure_ascii=False))
    print(f"Подготовлено пропущенных вопросов: {len(work)}. Файл: {args.bundle}")


class QwenJudge:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("В Colab нужно включить GPU.")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL, quantization_config=quantization, device_map={"": 0},
        ).eval()

    def classify(self, payload, expected_codes):
        messages = [
            {"role": "system", "content": gen.SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_length = inputs["input_ids"].shape[1]
        try:
            if prompt_length > 8192:
                raise ValueError("пачка длиннее 8192 токенов")
            inputs = inputs.to(self.model.device)
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **inputs, max_new_tokens=384, do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            text = self.tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
            return gen.parse_labels(text, expected_codes)
        except ValueError as error:
            positive, *candidates = payload["passages"]
            if len(candidates) < 2:
                raise gen.InvalidJudgeReply(str(error)) from error
            print(f"Делю пачку Qwen из {len(candidates)} кандидатов ({error}).", flush=True)

        middle = len(candidates) // 2
        left, right = [
            self.classify({**payload, "passages": [positive, *group]},
                          ["P0", *(passage["code"] for passage in group)])
            for group in (candidates[:middle], candidates[middle:])
        ]
        return {**left, **right, "P0": left["P0"] if left["P0"] == right["P0"] else "uncertain"}


def label(args):
    bundle = json.loads(args.bundle.read_text(encoding="utf-8-sig"))
    work = bundle["work"]
    limit = args.limit if args.limit is not None else len(work)
    if limit < 1:
        raise ValueError("--limit должен быть положительным.")
    recovered = read_rows(args.output) if args.output.exists() else []
    if any(row.get("source_run") != bundle["source_run"] for row in recovered):
        raise ValueError("Выходной файл относится к другому прогону. Задай другой --output.")
    done = {row["question_index"] for row in recovered}
    pending = [row for row in work[:limit] if row["question_index"] not in done]
    if not pending:
        print(f"Новых вопросов для разметки нет. Готово: {len(recovered)}.")
        return
    judge = QwenJudge()
    for item in pending:
        try:
            example, reason = gen.collect_example(
                judge, item["query"], item["positive_id"], item["hard"], item["easy"], bundle["points"],
            )
        except gen.InvalidJudgeReply as error:
            example, reason = None, str(error)
        if example is None:
            print(f"Вопрос {item['question_index'] + 1}: пропуск ({reason}).", flush=True)
            continue
        recovered.append({**example, "judge_model": QWEN_MODEL, "source_run": bundle["source_run"],
                          "question_index": item["question_index"]})
        write_jsonl(args.output, recovered)
        print(f"Вопрос {item['question_index'] + 1}: сохранены 5 сложных и 1 простой негатив.", flush=True)
    print(f"Восстановлено примеров: {len(recovered)}. Файл: {args.output}")


def merge(args):
    if args.output.resolve() in {args.source.resolve(), args.recovered.resolve()}:
        raise ValueError("--output должен отличаться от файлов, которые сливаем.")
    source = read_rows(args.source)
    recovered = read_rows(args.recovered)
    merged = {}
    recovered_count = 0
    for default_judge, rows in ((args.primary_model, source), (QWEN_MODEL, recovered)):
        for row in rows:
            hard = row["hard_negative_ids"]
            if not isinstance(hard, list) or len(hard) != gen.HARD_NEGATIVES_REQUIRED:
                raise ValueError(f"У примера {row['positive_id']} должно быть ровно 5 hard negatives.")
            negatives = set([*hard, row["easy_negative_id"]])
            positives = {row["positive_id"], *row.get("other_positive_ids", [])}
            if len(negatives) != gen.HARD_NEGATIVES_REQUIRED + 1 or negatives & positives:
                raise ValueError(f"Повтор или пересечение меток у примера {row['positive_id']}.")
            key = (gen.canonical_text(row["query"]), row["positive_id"])
            if key not in merged:
                example = {name: value for name, value in row.items() if name not in ("source_run", "question_index")}
                example["judge_model"] = row.get("judge_model", default_judge)
                merged[key] = example
                if rows is recovered:
                    recovered_count += 1
    write_jsonl(args.output, merged.values())
    print(f"Добавлено примеров Qwen: {recovered_count}. Всего: {len(merged)}. Файл: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=Path("parsed/negative_samples_5hard_retry.jsonl"))
    prep.add_argument("--bundle", type=Path, default=Path("qwen_retry_bundle.json"))
    prep.add_argument("--project-dir", type=Path)
    prep.add_argument("--questions", type=Path)
    prep.add_argument("--train-documents", type=Path)
    prep.add_argument("--scope", default=os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_B2B"))
    prep.add_argument("--primary-model", default="GigaChat-3-Pro")
    prep.set_defaults(action=prepare)

    local = commands.add_parser("label")
    local.add_argument("--bundle", type=Path, default=Path("qwen_retry_bundle.json"))
    local.add_argument("--output", type=Path, default=Path("negative_samples_qwen.jsonl"))
    local.add_argument("--limit", type=int)
    local.set_defaults(action=label)

    combined = commands.add_parser("merge")
    combined.add_argument("--source", type=Path, default=Path("parsed/negative_samples_5hard_retry.jsonl"))
    combined.add_argument("--recovered", type=Path, default=Path("negative_samples_qwen.jsonl"))
    combined.add_argument("--output", type=Path, default=Path("parsed/negative_samples_merged.jsonl"))
    combined.add_argument("--primary-model", default="GigaChat-3-Pro")
    combined.set_defaults(action=merge)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
