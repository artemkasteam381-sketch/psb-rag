r"""Первичная проверка вопросов формата {"query": "...", "point_id": "..."}.

Запуск из корня проекта: python .\proga\test_data.py
Исходные файлы не изменяются. Отчёты обновляются в parsed/audit_v2.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path


# Скрипт можно положить в proga или прямо в корень проекта.
folder = Path(__file__).resolve().parent
PROJECT_DIR = folder.parent if folder.name.lower() == "proga" else folder
PARSED = PROJECT_DIR / "parsed"
QUESTIONS = PARSED / "questions_v2.jsonl"
POINTS = PARSED / "generation_points.jsonl"
REPORT = PARSED / "audit_v2"


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def normalize(query):
    # Игнорируем регистр, лишние пробелы и конечную пунктуацию.
    # Числа, дефисы и знаки внутри запроса сохраняем.
    return " ".join(query.casefold().split()).rstrip("?.! ").strip()


def is_header(text):
    # Приблизительно распознаёт заголовки вида «3. Арендная плата».
    # Не используем окончание #point-0 как признак заголовка.
    return bool(re.fullmatch(r"\d+\.\s+[^.\n!?]{1,100}", text.strip()))


def read_points():
    points = {}
    with POINTS.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                point = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{POINTS.name}, строка {number}: {error}")
            if not isinstance(point, dict) or not has_text(point.get("point_id")):
                raise SystemExit(f"{POINTS.name}, строка {number}: нет point_id")
            pid = point["point_id"]
            if pid in points:
                raise SystemExit(f"В исходных пунктах повторяется ID {pid}")
            if not isinstance(point.get("text"), str):
                raise SystemExit(f"{POINTS.name}, строка {number}: проверь text")
            points[pid] = point

    if not points:
        raise SystemExit(f"Файл {POINTS.name} пуст.")
    return points


def write_report(name, rows):
    with (REPORT / name).open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    for path in (QUESTIONS, POINTS):
        if not path.is_file():
            raise SystemExit(f"Файл не найден: {path}")

    points = read_points()
    headers = {pid for pid, p in points.items() if is_header(p["text"])}
    counts = Counter()
    unique_counts = Counter()
    errors = Counter()
    unknown_ids = set()
    bad = []
    duplicates = []
    header_questions = []
    first_line = {}
    by_query = defaultdict(dict)
    total = 0

    with QUESTIONS.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                errors["Повреждённый JSON"] += 1
                bad.append({"line": number, "error": str(error), "raw": line.rstrip()})
                continue

            if not isinstance(row, dict):
                reason = "Ожидался объект JSON"
            elif not has_text(row.get("query")) or not normalize(row["query"]):
                reason = "Пустой или некорректный query"
            elif not has_text(row.get("point_id")):
                reason = "Пустой или некорректный point_id"
            elif row["point_id"] not in points:
                reason = "Несуществующий point_id"
                unknown_ids.add(row["point_id"])
            else:
                reason = None

            if reason:
                errors[reason] += 1
                bad.append({"line": number, "error": reason, "record": row})
                continue

            pid = row["point_id"]
            query = row["query"].strip()
            key = normalize(query)
            counts[pid] += 1

            if pid in headers:
                header_questions.append({"line": number, "query": query,
                                         "point_id": pid, "text": points[pid]["text"]})

            # Повтором считаем только совпадение и вопроса, и ID.
            pair = (key, pid)
            if pair in first_line:
                duplicates.append({"line": number, "first_line": first_line[pair],
                                   "query": query, "point_id": pid})
                continue

            first_line[pair] = number
            unique_counts[pid] += 1
            by_query[key][pid] = {"line": number, "query": query, "point_id": pid,
                                  "reference": points[pid].get("reference"),
                                  "text": points[pid]["text"]}

    # Один вопрос может подходить нескольким пунктам. Отмечаем для проверки.
    multi = [{"normalized_query": key, "matches": list(matches.values())}
             for key, matches in by_query.items() if len(matches) > 1]
    missing = [p for pid, p in points.items() if not counts[pid]]
    other_ids = set(points) - headers
    covered_other = other_ids & set(counts)
    valid = sum(counts.values())
    distribution = Counter(counts[pid] for pid in points)

    summary = []

    def show(message):
        summary.append(message)
        print(message)

    show("=== ВОПРОСЫ V2 ===")
    show(f"Всего непустых строк: {total}")
    show(f"Корректный формат и существующий ID: {valid}")
    show(f"Проблемных строк: {len(bad)}")
    for reason, count in errors.items():
        show(f"  {reason}: {count}")
    show(f"Разных неизвестных ID: {len(unknown_ids)}")
    show(f"Уникальных формулировок после нормализации: {len(by_query)}")
    show(f"Уникальных пар вопрос + пункт: {len(first_line)}")
    show(f"Лишних повторов одной пары: {len(duplicates)}")
    show(f"Формулировок с несколькими ID: {len(multi)}")

    show("\n=== ПОКРЫТИЕ ===")
    show(f"Покрыто пунктов: {len(counts)} из {len(points)} ({len(counts)/len(points):.1%})")
    show(f"Пунктов без вопросов: {len(missing)}")
    show(f"Предполагаемых заголовков во всей базе: {len(headers)}")
    show(f"Вопросов к предполагаемым заголовкам: {len(header_questions)}")
    if other_ids:
        show(f"Покрытие без предполагаемых заголовков: {len(covered_other)} "
             f"из {len(other_ids)} ({len(covered_other)/len(other_ids):.1%})")
        show(f"Пропущено без предполагаемых заголовков: {len(other_ids - covered_other)}")
        show(f"Уникальных пар без предполагаемых заголовков: "
             f"{sum(unique_counts[pid] for pid in other_ids)}")
    if counts:
        show(f"Среднее вопросов на покрытый пункт: {valid/len(counts):.2f}")

    show("\n=== ЧИСЛО ВОПРОСОВ НА ПУНКТ (ВКЛЮЧАЯ ПОВТОРЫ) ===")
    for n, amount in sorted(distribution.items()):
        show(f"Вопросов: {n} | пунктов: {amount}")

    for title, rows in [("ПРОБЛЕМНЫЕ СТРОКИ", bad), ("ПРОПУЩЕННЫЕ ПУНКТЫ", missing),
                        ("ВОПРОСЫ К ЗАГОЛОВКАМ", header_questions)]:
        if rows:
            show(f"\n=== {title} (ДО 3 ПРИМЕРОВ) ===")
            for row in rows[:3]:
                if rows is missing:
                    show(f"{row['point_id']} | {row['text'][:160]}")
                else:
                    show(json.dumps(row, ensure_ascii=False)[:300])

    REPORT.mkdir(exist_ok=True)
    write_report("errors.jsonl", bad)
    write_report("missing_points.jsonl", missing)
    write_report("header_questions.jsonl", header_questions)
    write_report("duplicates.jsonl", duplicates)
    write_report("multiple_ids.jsonl", multi)
    write_report("coverage.jsonl", (
        {"point_id": pid, "reference": p.get("reference"), "text": p["text"],
         "possible_header": pid in headers, "questions": counts[pid],
         "unique_questions": unique_counts[pid]} for pid, p in points.items()
    ))
    (REPORT / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nОтчёты сохранены в {REPORT}")


if __name__ == "__main__":
    main()
