"""Запуск E на размеченных черновиках без исправления генератором."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
import sys
from uuid import uuid4

from app import HERE, PROJECT, load_blocks


def summarize(rows):
    counts = Counter((row["expected"], row["state"]) for row in rows)
    substantive = ("answered", "partial")
    decided = sum(row["state"] in ("passed", "validation_failed") for row in rows)
    return {
        "valid_examples": sum(row["expected"] == "pass" for row in rows),
        "invalid_examples": sum(row["expected"] == "fail" for row in rows),
        "incorrectly_accepted": counts["fail", "passed"],
        "incorrectly_rejected": counts["pass", "validation_failed"],
        "sent_to_human": sum(row["state"] == "review_required" for row in rows),
        "technical_errors": sum(row["state"] not in ("passed", "validation_failed", "review_required") for row in rows),
        "decision_coverage": decided / len(rows),
        "substantive_drafts_before_e": sum(row["draft_status"] in substantive for row in rows),
        "substantive_drafts_passed_e": sum(row["draft_status"] in substantive and row["state"] == "passed" for row in rows),
        "median_seconds": median(row["elapsed_seconds"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-dir", type=Path, default=PROJECT / "block B")
    parser.add_argument("--d-dir", type=Path, default=PROJECT / "block D")
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL", "qwen3.5:4b"))
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--case", default="all")
    parser.add_argument("--judge-num-ctx", type=int, default=16384)
    parser.add_argument("--judge-num-predict", type=int, default=2048)
    parser.add_argument("--guardrails", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "data" / "evaluation" / (uuid4().hex + ".json"))
    args = parser.parse_args()
    http = load_blocks(args.b_dir, args.d_dir)
    from examples import CASES, example_report
    from report_io import write_json
    from verification import verify
    if args.case != "all" and args.case not in CASES:
        parser.error("Доступны all и " + ", ".join(CASES))
    client = http.OllamaClient(http.Settings(model=args.model, base_url=args.base_url, num_ctx=args.judge_num_ctx,
                                             num_predict=args.judge_num_predict))
    rows = []
    for name in CASES if args.case == "all" else [args.case]:
        d = example_report(name, args.d_dir, http, args.model)
        result = verify(d, judge=client, guardrails=args.guardrails)
        expected = CASES[name][1]
        rows.append({"case": name, "expected": expected, "state": result["state"],
                     "draft_status": d["draft"]["status"], "elapsed_seconds": result["elapsed_seconds"],
                     "checks": result["checks"], "issues": result["issues"]})
        print(f"{name}: ожидается {expected}, получено {result['state']}, {result['elapsed_seconds']:.2f} с.", flush=True)
    summary = summarize(rows)
    path = write_json(args.output, {"model": args.model, "rows": rows, "summary": summary})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Отчёт:", path)
    if summary["technical_errors"]:
        return 1
    return 2 if any(summary[k] for k in ("incorrectly_accepted", "incorrectly_rejected", "sent_to_human")) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print("Ошибка:", exc, file=sys.stderr)
        raise SystemExit(1)
