"""Реальные вызовы Qwen на фиксированных контекстах; смысл проверяется вручную."""

import argparse
from pathlib import Path
import sys

from app import CASES, HERE, load_example
from answer_generator import display_answer, generate_answer
from runtime import add_model_arguments, load_http_client, make_client, save_d_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--b-dir", type=Path, default=HERE.parent / "block B")
    parser.add_argument("--case", choices=[*CASES, "all"], default="rent")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    http = load_http_client(args.b_dir)
    selected = CASES if args.case == "all" else [args.case]
    successful = True
    for name in selected:
        context = load_example(name)
        print("\nПример:", name)
        print("Проверить вручную:", context["manual_expectation"])
        report = generate_answer(context, make_client(http, args, context))
        report.update(example=name, manual_expectation=context["manual_expectation"])
        path = save_d_report(report, HERE)
        display_answer(report, as_json=args.json)
        print("Отчёт:", path)
        successful = successful and report["state"] == "draft_ready"
        if report["state"] == "generation_error":
            break
    print("\nУспех программных проверок не заменяет ручную проверку смысла и полноты ответа.")
    return 0 if successful else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print("Ошибка:", error, file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nПроверка остановлена.")
        raise SystemExit(130)
