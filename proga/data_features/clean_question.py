import json
from pathlib import Path

parsed = Path(__file__).resolve().parents[1] / "parsed"

source = parsed / "questions_v2.jsonl"
report = parsed / "audit_v2" / "header_questions.jsonl"
output = parsed / "questions_v2_clean.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def question_key(row):
    return row["query"], row["point_id"]


excluded = {question_key(row) for row in read_jsonl(report)}
questions = read_jsonl(source)
cleaned = [row for row in questions if question_key(row) not in excluded]

with output.open("w", encoding="utf-8") as file:
    for row in cleaned:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Было: {len(questions)}")
print(f"Исключено: {len(questions) - len(cleaned)}")
print(f"Осталось: {len(cleaned)}")
print(f"Результат: {output}")