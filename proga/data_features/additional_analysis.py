"""
Дополнительный анализ качества retrieval:
- парный bootstrap для Recall@K, MRR и nDCG@10;
- доверительные интервалы для метрик и разностей между моделями;
- анализ общих и индивидуальных ошибок;
- сравнение рангов по каждому вопросу;
- метрики по reference;
- диагностические графики.

Ожидаемая структура:
project/
    parsed/
        evaluation/
            bge_m3_results.csv
            qwen3_06b_results.csv
            qwen3_4b_results.csv
    proga/
        additional_analysis.py

Запуск из корня проекта:
    python .\proga\additional_analysis.py
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_DIR / "parsed" / "evaluation"
OUTPUT_DIR = EVAL_DIR / "additional_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["bge_m3", "qwen3_06b", "qwen3_4b"]

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42
TOP_K_ERROR = 10

# Минимум вопросов в reference, чтобы выводить отдельную строку
MIN_QUESTIONS_PER_REFERENCE = 5

METRICS = [
    "Recall@1",
    "Recall@3",
    "Recall@5",
    "Recall@10",
    "MRR",
    "MRR@10",
    "nDCG@10",
]


# ============================================================
# ЗАГРУЗКА И ПРОВЕРКА РЕЗУЛЬТАТОВ
# ============================================================

def load_model_results(model_name):
    path = EVAL_DIR / f"{model_name}_results.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл результатов модели: {path}"
        )

    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {
        "question_index",
        "query",
        "target_point_id",
        "rank",
        "target_score",
        "top1_point_id",
        "top1_score",
        "target_reference",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"В {path.name} отсутствуют столбцы: {sorted(missing)}"
        )

    df["question_index"] = pd.to_numeric(
        df["question_index"], errors="raise"
    ).astype(int)

    df["rank"] = pd.to_numeric(
        df["rank"], errors="raise"
    ).astype(int)

    if df["question_index"].duplicated().any():
        duplicates = df.loc[
            df["question_index"].duplicated(),
            "question_index"
        ].tolist()

        raise ValueError(
            f"{path.name}: повторяются question_index: {duplicates[:10]}"
        )

    if (df["rank"] < 1).any():
        raise ValueError(
            f"{path.name}: rank должен быть положительным "
            "и начинаться с 1"
        )

    df = df.set_index("question_index").sort_index()

    return df


def load_and_align_results():
    results = {
        model: load_model_results(model)
        for model in MODELS
    }

    index_sets = {
        model: set(df.index)
        for model, df in results.items()
    }

    common_indices = sorted(set.intersection(*index_sets.values()))

    if not common_indices:
        raise ValueError(
            "У моделей нет общих question_index. "
            "Нельзя выполнить парное сравнение."
        )

    report_lines = [
        f"{model}: {len(results[model])} вопросов"
        for model in MODELS
    ]

    report_lines.append(
        f"Общих вопросов у всех моделей: {len(common_indices)}"
    )

    for model in MODELS:
        missing = sorted(
            set.union(*index_sets.values()) - index_sets[model]
        )
        report_lines.append(
            f"{model}: отсутствует относительно объединения: "
            f"{len(missing)}"
        )

    aligned = {
        model: results[model].loc[common_indices].copy()
        for model in MODELS
    }

    # Проверяем, что сравниваем одни и те же вопросы
    base = aligned[MODELS[0]]

    for model in MODELS[1:]:
        current = aligned[model]

        query_mismatch = (
            base["query"].astype(str).to_numpy()
            != current["query"].astype(str).to_numpy()
        )

        target_mismatch = (
            base["target_point_id"].astype(str).to_numpy()
            != current["target_point_id"].astype(str).to_numpy()
        )

        if query_mismatch.any():
            bad = np.flatnonzero(query_mismatch)[:10]
            raise ValueError(
                f"{model}: тексты запросов не совпадают с "
                f"{MODELS[0]} на позициях {bad.tolist()}"
            )

        if target_mismatch.any():
            bad = np.flatnonzero(target_mismatch)[:10]
            raise ValueError(
                f"{model}: target_point_id не совпадает с "
                f"{MODELS[0]} на позициях {bad.tolist()}"
            )

    (OUTPUT_DIR / "alignment_report.txt").write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\n".join(report_lines))

    if len(common_indices) < len(set.union(*index_sets.values())):
        warnings.warn(
            "У моделей разное количество результатов. "
            "Сравнение будет выполнено только на общих вопросах."
        )

    return aligned


# ============================================================
# ПОКАЗАТЕЛИ ДЛЯ КАЖДОГО ОТДЕЛЬНОГО ВОПРОСА
# ============================================================

def per_query_metric_values(ranks):
    ranks = np.asarray(ranks, dtype=np.int32)

    return {
        "Recall@1": (ranks <= 1).astype(float),
        "Recall@3": (ranks <= 3).astype(float),
        "Recall@5": (ranks <= 5).astype(float),
        "Recall@10": (ranks <= 10).astype(float),
        "MRR": 1.0 / ranks,
        "MRR@10": np.where(ranks <= 10, 1.0 / ranks, 0.0),
        "nDCG@10": np.where(
            ranks <= 10,
            1.0 / np.log2(ranks + 1),
            0.0
        ),
    }


# ============================================================
# PAIRED BOOTSTRAP
# ============================================================

def bootstrap_analysis(aligned):
    rng = np.random.default_rng(RANDOM_SEED)

    n = len(aligned[MODELS[0]])

    if n < 2:
        raise ValueError("Недостаточно общих вопросов для bootstrap.")

    # Одна и та же выборка индексов для всех моделей:
    # это парный bootstrap, сохраняющий соответствие вопросов.
    bootstrap_indices = rng.integers(
        0,
        n,
        size=(BOOTSTRAP_ITERATIONS, n),
        dtype=np.int32
    )

    values = {}
    point_estimates = {}

    for model in MODELS:
        ranks = aligned[model]["rank"].to_numpy()
        values[model] = per_query_metric_values(ranks)

        point_estimates[model] = {
            metric: float(values[model][metric].mean())
            for metric in METRICS
        }

    # Доверительные интервалы каждой модели
    ci_rows = []

    for model in MODELS:
        for metric in METRICS:
            per_query = values[model][metric]

            bootstrap_means = per_query[bootstrap_indices].mean(axis=1)

            low, high = np.percentile(
                bootstrap_means,
                [2.5, 97.5]
            )

            ci_rows.append({
                "model": model,
                "metric": metric,
                "estimate": point_estimates[model][metric],
                "ci_95_low": float(low),
                "ci_95_high": float(high),
                "n": n,
            })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(
        OUTPUT_DIR / "bootstrap_confidence_intervals.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Парные интервалы разностей.
    # Положительная разность означает преимущество первой модели.
    pair_rows = []

    pairs = [
        ("qwen3_4b", "bge_m3"),
        ("qwen3_4b", "qwen3_06b"),
        ("bge_m3", "qwen3_06b"),
    ]

    for model_a, model_b in pairs:
        for metric in METRICS:
            a = values[model_a][metric]
            b = values[model_b][metric]

            point_delta = float(a.mean() - b.mean())

            bootstrap_a = a[bootstrap_indices].mean(axis=1)
            bootstrap_b = b[bootstrap_indices].mean(axis=1)

            bootstrap_delta = bootstrap_a - bootstrap_b

            low, high = np.percentile(
                bootstrap_delta,
                [2.5, 97.5]
            )

            pair_rows.append({
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "delta_a_minus_b": point_delta,
                "ci_95_low": float(low),
                "ci_95_high": float(high),
                "ci_excludes_zero": bool(low > 0 or high < 0),
                "n": n,
            })

    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(
        OUTPUT_DIR / "paired_bootstrap_differences.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return ci_df, pair_df


# ============================================================
# ОБЩАЯ ТАБЛИЦА РАНГОВ И ОШИБОК
# ============================================================

def build_comparison_table(aligned):
    base = aligned[MODELS[0]]

    comparison = pd.DataFrame(index=base.index)

    comparison["query"] = base["query"].astype(str)
    comparison["target_point_id"] = base["target_point_id"].astype(str)
    comparison["target_reference"] = base["target_reference"].fillna("").astype(str)

    for model in MODELS:
        df = aligned[model]

        comparison[f"rank_{model}"] = df["rank"].astype(int)
        comparison[f"target_score_{model}"] = pd.to_numeric(
            df["target_score"], errors="coerce"
        )
        comparison[f"top1_point_id_{model}"] = df["top1_point_id"].astype(str)
        comparison[f"top1_score_{model}"] = pd.to_numeric(
            df["top1_score"], errors="coerce"
        )

        comparison[f"top1_correct_{model}"] = (
            df["top1_point_id"].astype(str)
            == df["target_point_id"].astype(str)
        )

        comparison[f"miss_top10_{model}"] = df["rank"] > TOP_K_ERROR

        if "top1_reference" in df.columns:
            comparison[f"top1_reference_{model}"] = (
                df["top1_reference"].fillna("").astype(str)
            )

        if "top10" in df.columns:
            comparison[f"top10_{model}"] = df["top10"].fillna("").astype(str)

    rank_columns = [f"rank_{model}" for model in MODELS]

    comparison["best_rank"] = comparison[rank_columns].min(axis=1)
    comparison["worst_rank"] = comparison[rank_columns].max(axis=1)
    comparison["rank_spread"] = (
        comparison["worst_rank"] - comparison["best_rank"]
    )

    comparison["all_models_miss_top10"] = comparison[
        [f"miss_top10_{model}" for model in MODELS]
    ].all(axis=1)

    comparison["all_models_hit_top10"] = comparison[
        [f"miss_top10_{model}" for model in MODELS]
    ].eq(False).all(axis=1)

    comparison.to_csv(
        OUTPUT_DIR / "rank_comparison_all_questions.csv",
        index_label="question_index",
        encoding="utf-8-sig"
    )

    # Общие ошибки
    common_misses = comparison[
        comparison["all_models_miss_top10"]
    ].copy()

    common_misses.sort_values(
        "rank_spread",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / "common_misses_top10.csv",
        index_label="question_index",
        encoding="utf-8-sig"
    )

    # Для каждой модели: не нашла, а обе другие нашли
    for model in MODELS:
        other_models = [m for m in MODELS if m != model]

        own_miss = comparison[f"miss_top10_{model}"]

        others_hit = (
            ~comparison[f"miss_top10_{other_models[0]}"]
            & ~comparison[f"miss_top10_{other_models[1]}"]
        )

        unique_misses = comparison[own_miss & others_hit].copy()

        unique_misses.sort_values(
            f"rank_{model}",
            ascending=False
        ).to_csv(
            OUTPUT_DIR / f"unique_misses_{model}.csv",
            index_label="question_index",
            encoding="utf-8-sig"
        )

    # Вопросы с максимальным расхождением рангов
    comparison.sort_values(
        "rank_spread",
        ascending=False
    ).head(200).to_csv(
        OUTPUT_DIR / "largest_rank_disagreements.csv",
        index_label="question_index",
        encoding="utf-8-sig"
    )

    return comparison


# ============================================================
# ПЕРЕСЕЧЕНИЕ ОШИБОК
# ============================================================

def error_overlap_analysis(comparison):
    miss_columns = [
        f"miss_top10_{model}"
        for model in MODELS
    ]

    miss_matrix = comparison[miss_columns].astype(bool)

    overlap_rows = []

    for model_a in MODELS:
        for model_b in MODELS:
            a = miss_matrix[f"miss_top10_{model_a}"].to_numpy()
            b = miss_matrix[f"miss_top10_{model_b}"].to_numpy()

            intersection = int(np.sum(a & b))
            union = int(np.sum(a | b))

            jaccard = intersection / union if union else 1.0

            overlap_rows.append({
                "model_a": model_a,
                "model_b": model_b,
                "both_missed": intersection,
                "either_missed": union,
                "jaccard": jaccard,
            })

    overlap_df = pd.DataFrame(overlap_rows)

    overlap_df.to_csv(
        OUTPUT_DIR / "error_overlap.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return miss_matrix, overlap_df


# ============================================================
# АНАЛИЗ ПО ДОКУМЕНТАМ / REFERENCE
# ============================================================

def reference_analysis(comparison):
    rows = []

    grouped = comparison.groupby(
        "target_reference",
        dropna=False
    )

    for reference, group in grouped:
        if len(group) < MIN_QUESTIONS_PER_REFERENCE:
            continue

        row = {
            "reference": reference,
            "questions": len(group),
        }

        for model in MODELS:
            ranks = group[f"rank_{model}"].to_numpy()

            row[f"Recall@1_{model}"] = float(np.mean(ranks <= 1))
            row[f"Recall@5_{model}"] = float(np.mean(ranks <= 5))
            row[f"Recall@10_{model}"] = float(np.mean(ranks <= 10))
            row[f"MRR_{model}"] = float(np.mean(1 / ranks))

        rows.append(row)

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "questions",
            ascending=False
        )

    result.to_csv(
        OUTPUT_DIR / "metrics_by_reference.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


# ============================================================
# ГРАФИКИ
# ============================================================

def create_plots(ci_df, pair_df, comparison, miss_matrix, overlap_df):
    plt.rcParams["figure.figsize"] = (10, 6)

    # 1. Bootstrap CI для Recall@1, Recall@5, Recall@10 и MRR
    selected_metrics = [
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR",
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(selected_metrics))
    width = 0.23

    for i, model in enumerate(MODELS):
        subset = (
            ci_df[ci_df["model"] == model]
            .set_index("metric")
            .loc[selected_metrics]
        )

        estimates = subset["estimate"].to_numpy()
        lows = subset["ci_95_low"].to_numpy()
        highs = subset["ci_95_high"].to_numpy()

        positions = x + (i - 1) * width

        ax.bar(
            positions,
            estimates,
            width,
            label=model,
            alpha=0.85
        )

        ax.errorbar(
            positions,
            estimates,
            yerr=[
                estimates - lows,
                highs - estimates
            ],
            fmt="none",
            ecolor="black",
            capsize=3,
            linewidth=1
        )

    ax.set_xticks(x)
    ax.set_xticklabels(selected_metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Метрики retrieval с 95% bootstrap CI")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "bootstrap_metric_intervals.png",
        dpi=180
    )
    plt.close(fig)

    # 2. Доверительные интервалы парных разностей
    selected_pair_metrics = [
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR",
        "nDCG@10",
    ]

    pairs = [
        ("qwen3_4b", "bge_m3"),
        ("qwen3_4b", "qwen3_06b"),
        ("bge_m3", "qwen3_06b"),
    ]

    fig, axes = plt.subplots(
        1,
        len(pairs),
        figsize=(16, 6),
        sharey=True
    )

    for ax, (model_a, model_b) in zip(axes, pairs):
        subset = pair_df[
            (pair_df["model_a"] == model_a)
            & (pair_df["model_b"] == model_b)
            & (pair_df["metric"].isin(selected_pair_metrics))
        ].set_index("metric").loc[selected_pair_metrics]

        y = np.arange(len(selected_pair_metrics))
        delta = subset["delta_a_minus_b"].to_numpy()
        low = subset["ci_95_low"].to_numpy()
        high = subset["ci_95_high"].to_numpy()

        ax.errorbar(
            delta,
            y,
            xerr=[delta - low, high - delta],
            fmt="o",
            capsize=4
        )

        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(selected_pair_metrics)
        ax.set_title(f"{model_a} − {model_b}")
        ax.set_xlabel("Разность метрик")
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Парные bootstrap-интервалы разностей метрик\n"
        "Положительное значение — преимущество первой модели"
    )
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "paired_bootstrap_differences.png",
        dpi=180
    )
    plt.close(fig)

    # 3. Пересечение ошибок: Jaccard
    pivot = overlap_df.pivot(
        index="model_a",
        columns="model_b",
        values="jaccard"
    ).reindex(index=MODELS, columns=MODELS)

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        pivot.to_numpy(),
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, rotation=25, ha="right")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    ax.set_title("Сходство наборов ошибок (Jaccard)")

    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            ax.text(
                j,
                i,
                f"{pivot.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax, label="Jaccard")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "error_overlap_jaccard.png",
        dpi=180
    )
    plt.close(fig)

    # 4. Распределение рангов до 20 и за пределами 20
    fig, ax = plt.subplots(figsize=(11, 6))

    bins = np.arange(0.5, 22.5, 1)

    for model in MODELS:
        ranks = comparison[f"rank_{model}"].to_numpy()
        clipped = np.minimum(ranks, 21)

        ax.hist(
            clipped,
            bins=bins,
            alpha=0.45,
            label=model
        )

    ax.set_xlabel("Ранг правильного пункта (21 = ранг > 20)")
    ax.set_ylabel("Количество вопросов")
    ax.set_title("Распределение рангов правильного пункта")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rank_histogram.png",
        dpi=180
    )
    plt.close(fig)

    # 5. CDF рангов
    fig, ax = plt.subplots(figsize=(10, 6))

    max_rank = min(
        30,
        int(comparison[
            [f"rank_{m}" for m in MODELS]
        ].to_numpy().max())
    )

    ks = np.arange(1, max_rank + 1)

    for model in MODELS:
        ranks = comparison[f"rank_{model}"].to_numpy()

        recall = [
            np.mean(ranks <= k)
            for k in ks
        ]

        ax.plot(
            ks,
            recall,
            marker="o",
            markersize=3,
            label=model
        )

    ax.set_xlabel("K")
    ax.set_ylabel("Доля вопросов, где правильный пункт в top-K")
    ax.set_title("Накопленная доля найденных правильных пунктов")
    ax.set_xticks(ks)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rank_cdf.png",
        dpi=180
    )
    plt.close(fig)


# ============================================================
# КРАТКИЙ ТЕКСТОВЫЙ ОТЧЁТ
# ============================================================

def write_summary(ci_df, pair_df, comparison, overlap_df):
    lines = []

    lines.append("ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ RETRIEVAL")
    lines.append("=" * 60)
    lines.append(f"Общих вопросов: {len(comparison)}")
    lines.append("")

    lines.append("МЕТРИКИ И 95% BOOTSTRAP CI")
    lines.append("-" * 60)

    for model in MODELS:
        lines.append(f"\n{model}")

        subset = ci_df[ci_df["model"] == model]

        for _, row in subset.iterrows():
            lines.append(
                f"{row['metric']}: "
                f"{row['estimate']:.4f} "
                f"[{row['ci_95_low']:.4f}; "
                f"{row['ci_95_high']:.4f}]"
            )

    lines.append("\n\nПАРНЫЕ РАЗНОСТИ")
    lines.append("-" * 60)
    lines.append(
        "Положительная разность означает преимущество model_a."
    )

    for _, row in pair_df.iterrows():
        lines.append(
            f"{row['model_a']} - {row['model_b']} | "
            f"{row['metric']}: "
            f"{row['delta_a_minus_b']:+.4f} "
            f"[{row['ci_95_low']:+.4f}; "
            f"{row['ci_95_high']:+.4f}] | "
            f"CI excludes 0: {row['ci_excludes_zero']}"
        )

    lines.append("\n\nОШИБКИ TOP-10")
    lines.append("-" * 60)

    for model in MODELS:
        count = int(comparison[f"miss_top10_{model}"].sum())
        lines.append(
            f"{model}: {count} ошибок из {len(comparison)}"
        )

    lines.append(
        "Общие ошибки всех моделей: "
        f"{int(comparison['all_models_miss_top10'].sum())}"
    )

    lines.append("\nПЕРЕСЕЧЕНИЕ ОШИБОК (JACCARD)")
    lines.append("-" * 60)

    for _, row in overlap_df.iterrows():
        if row["model_a"] < row["model_b"]:
            lines.append(
                f"{row['model_a']} / {row['model_b']}: "
                f"{row['jaccard']:.4f}, "
                f"общих ошибок: {row['both_missed']}"
            )

    lines.append("\n")
    lines.append(
        "Важно: bootstrap CI оценивают неопределённость на текущем "
        "наборе вопросов. Они не исправляют возможные ошибки "
        "исходной разметки и не доказывают качество на реальных "
        "пользовательских запросах."
    )

    text = "\n".join(lines)

    (OUTPUT_DIR / "analysis_summary.txt").write_text(
        text,
        encoding="utf-8"
    )

    print("\n" + text)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ КАЧЕСТВА ПОИСКА")
    print("=" * 65)

    print("\n1. Загружаю и выравниваю результаты...")
    aligned = load_and_align_results()

    print("\n2. Выполняю paired bootstrap...")
    ci_df, pair_df = bootstrap_analysis(aligned)

    print("\n3. Формирую таблицу рангов и анализ ошибок...")
    comparison = build_comparison_table(aligned)

    print("\n4. Анализирую пересечение ошибок...")
    miss_matrix, overlap_df = error_overlap_analysis(comparison)

    print("\n5. Анализирую качество по reference...")
    reference_analysis(comparison)

    print("\n6. Строю графики...")
    create_plots(
        ci_df,
        pair_df,
        comparison,
        miss_matrix,
        overlap_df
    )

    print("\n7. Формирую текстовый отчёт...")
    write_summary(
        ci_df,
        pair_df,
        comparison,
        overlap_df
    )

    print("\n" + "=" * 65)
    print("АНАЛИЗ ЗАВЕРШЁН")
    print("Результаты сохранены в:")
    print(OUTPUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
