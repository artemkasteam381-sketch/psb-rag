
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# =====================================================
# НАСТРОЙКИ
# =====================================================

PROJECT_DIR = Path(r"C:\My_projects\psb")

INPUT_FILE = PROJECT_DIR / "parsed" / "generation_points.jsonl"
OUTPUT_DIR = PROJECT_DIR / "parsed" / "embeddings"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LENGTH = 2048

DEVICE = "cuda"


# =====================================================
# МОДЕЛИ
# =====================================================

MODELS = [
    {
        "name": "bge_m3",
        "model_id": "BAAI/bge-m3",
        "trust_remote_code": False,
        "batch_size": 2
    },
    {
        "name": "qwen3_06b",
        "model_id": "Qwen/Qwen3-Embedding-0.6B",
        "trust_remote_code": False,
        "batch_size": 1
    },
    {
        "name": "gte_qwen2_1.5b",
        "model_id": "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        "trust_remote_code": True,
        "batch_size": 1
    },
    {
        "name": "qwen3_4b",
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "trust_remote_code": False,
        "batch_size": 1
    }
]


# =====================================================
# ОБРАБОТКА CUDA / ROCM
# =====================================================

def is_oom_error(error):

    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True

    message = str(error).lower()

    return (
        "out of memory" in message
        or "hip out of memory" in message
        or "cuda out of memory" in message
    )


def clear_gpu_memory():

    try:
        torch.cuda.synchronize()
    except Exception:
        pass

    gc.collect()

    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


# =====================================================
# ПРОВЕРКА GPU
# =====================================================

print("=" * 60)
print("ПРОВЕРКА GPU")
print("=" * 60)

if not torch.cuda.is_available():
    raise RuntimeError("GPU недоступна!")

if torch.version.hip is None:
    raise RuntimeError("Установлен PyTorch без ROCm!")

print("PyTorch:", torch.__version__)
print("HIP:", torch.version.hip)
print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
y = x @ x

torch.cuda.synchronize()

print("Тест вычислений пройден!")
print("Устройство:", y.device)

del x, y
clear_gpu_memory()


# =====================================================
# ЗАГРУЗКА МОДЕЛИ
# =====================================================

def load_model(config):

    model_id = config["model_id"]

    print(f"Загружаю {config['name']} на GPU...", flush=True)

    try:

        model = SentenceTransformer(
            model_id,
            trust_remote_code=config["trust_remote_code"],
            device="cuda",
            model_kwargs={
                "torch_dtype": torch.float16
            }
        )

        model.max_seq_length = MAX_SEQ_LENGTH
        model.eval()

        devices = {
            parameter.device.type
            for parameter in model.parameters()
        }

        if devices != {"cuda"}:
            raise RuntimeError(
                f"Модель загружена не полностью на GPU: {devices}"
            )

        print("Модель успешно загружена на GPU!")

        return model, "cuda"

    except Exception as error:

        if not is_oom_error(error):
            raise

        print(
            "Не хватило памяти GPU при загрузке модели.",
            flush=True
        )

        clear_gpu_memory()

        print("Пробую загрузить модель на CPU...", flush=True)

        model = SentenceTransformer(
            model_id,
            trust_remote_code=config["trust_remote_code"],
            device="cpu"
        )

        model.max_seq_length = MAX_SEQ_LENGTH
        model.eval()

        print("Модель загружена на CPU!")

        return model, "cpu"


# =====================================================
# ГЕНЕРАЦИЯ С АВТОМАТИЧЕСКИМ ПЕРЕКЛЮЧЕНИЕМ
# =====================================================

def encode_batch(model, texts, device, batch_size, model_name):

    while True:

        try:

            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                device=device,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            return embeddings, device, batch_size

        except Exception as error:

            if device != "cuda" or not is_oom_error(error):
                raise

            print(
                f"\n[{model_name}] Недостаточно памяти GPU!",
                flush=True
            )

            clear_gpu_memory()

            # Сначала уменьшаем batch size

            if batch_size > 1:

                batch_size = max(1, batch_size // 2)

                print(
                    f"Повторяю с batch_size={batch_size}",
                    flush=True
                )

                continue

            # Если batch size уже равен 1,
            # переносим модель на CPU

            print(
                f"[{model_name}] Переношу модель на CPU...",
                flush=True
            )

            model.to("cpu")

            device = "cpu"
            batch_size = 1

            clear_gpu_memory()

            print(
                f"[{model_name}] Продолжаю вычисления на CPU.",
                flush=True
            )


# =====================================================
# ЧТЕНИЕ ПРОМЕЖУТОЧНЫХ РЕЗУЛЬТАТОВ
# =====================================================

def load_completed_ids(path):

    completed = set()

    if not path.exists():
        return completed

    valid_lines = []

    with open(path, "r+", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                result = json.loads(line)

                point_id = result.get("point_id")

                if point_id:
                    completed.add(point_id)
                    valid_lines.append(line)

            except json.JSONDecodeError:
                print(
                    "Обнаружена повреждённая последняя строка. "
                    "Удаляю её.",
                    flush=True
                )
                break

        # Оставляем только корректные строки
        file.seek(0)
        file.writelines(valid_lines)
        file.truncate()

    return completed


# =====================================================
# ЗАГРУЗКА ИСХОДНЫХ ДАННЫХ
# =====================================================

with open(INPUT_FILE, encoding="utf-8-sig") as file:

    points = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

total = len(points)

print("\nВсего пунктов:", total)


# =====================================================
# ОСНОВНОЙ ЦИКЛ
# =====================================================

results = {}

for config in MODELS:

    name = config["name"]

    output_file = OUTPUT_DIR / f"{name}.jsonl"
    partial_file = OUTPUT_DIR / f"{name}.partial.jsonl"

    print("\n" + "=" * 60)
    print(f"МОДЕЛЬ: {name}")
    print("=" * 60)

    started = perf_counter()

    model = None

    try:

        # ---------------------------------------------
        # Проверяем готовый результат
        # ---------------------------------------------

        if output_file.exists():

            existing_ids = load_completed_ids(output_file)

            if len(existing_ids) == total:

                print("Все эмбеддинги уже существуют. Пропускаю.")

                results[name] = "Уже готово"
                continue

            # Если файл неполный, используем его как
            # промежуточный результат

            if not partial_file.exists():
                output_file.replace(partial_file)

        # ---------------------------------------------
        # Загружаем уже сохранённые ID
        # ---------------------------------------------

        completed_ids = load_completed_ids(partial_file)

        pending_points = [
            point for point in points
            if point["point_id"] not in completed_ids
        ]

        print("Уже готово:", len(completed_ids))
        print("Осталось:", len(pending_points))

        if not pending_points:

            os.replace(partial_file, output_file)

            results[name] = "Успешно"
            continue

        # ---------------------------------------------
        # Загружаем модель
        # ---------------------------------------------

        model, current_device = load_model(config)

        current_batch_size = config["batch_size"]

        print(
            f"Начинаю генерацию. Устройство: {current_device}",
            flush=True
        )

        # ---------------------------------------------
        # Генерируем эмбеддинги
        # ---------------------------------------------

        with open(
            partial_file,
            "a",
            encoding="utf-8"
        ) as file:

            for start in range(
                0,
                len(pending_points),
                config["batch_size"]
            ):

                batch_points = pending_points[
                    start:start + config["batch_size"]
                ]

                batch_texts = [
                    point["text"]
                    for point in batch_points
                ]

                embeddings, current_device, current_batch_size = (
                    encode_batch(
                        model=model,
                        texts=batch_texts,
                        device=current_device,
                        batch_size=current_batch_size,
                        model_name=name
                    )
                )

                embeddings = np.asarray(
                    embeddings,
                    dtype=np.float32
                )

                if len(embeddings) != len(batch_points):
                    raise RuntimeError(
                        "Количество эмбеддингов не совпадает "
                        "с количеством исходных пунктов."
                    )

                for point, embedding in zip(
                    batch_points,
                    embeddings
                ):

                    result = {
                        "point_id": point["point_id"],
                        "chunk_ids": point.get("chunk_ids", []),
                        "embedding": embedding.tolist()
                    }

                    file.write(
                        json.dumps(
                            result,
                            ensure_ascii=False
                        ) + "\n"
                    )

                # Сохраняем после каждого батча
                file.flush()

                completed_ids.update(
                    point["point_id"]
                    for point in batch_points
                )

                print(
                    f"[{name}] "
                    f"{len(completed_ids)}/{total} "
                    f"| Device: {current_device} "
                    f"| Batch: {current_batch_size}",
                    flush=True
                )

        # ---------------------------------------------
        # Завершение модели
        # ---------------------------------------------

        if len(completed_ids) != total:

            raise RuntimeError(
                f"Не все пункты обработаны: "
                f"{len(completed_ids)}/{total}"
            )

        os.replace(partial_file, output_file)

        elapsed = perf_counter() - started

        results[name] = "Успешно"

        print(
            f"\n{name} завершена!"
            f"\nВремя: {elapsed / 60:.2f} мин."
            f"\nФайл: {output_file}",
            flush=True
        )

    except Exception as error:

        results[name] = f"Ошибка: {error}"

        print(
            f"\nОШИБКА {name}: {error}",
            flush=True
        )

        if partial_file.exists():

            print(
                f"Промежуточные результаты сохранены: "
                f"{partial_file}",
                flush=True
            )

    finally:

        if model is not None:
            del model

        clear_gpu_memory()

        print("Память освобождена.", flush=True)


# =====================================================
# ИТОГОВАЯ СТАТИСТИКА
# =====================================================

print("\n" + "=" * 60)
print("ИТОГИ ГЕНЕРАЦИИ")
print("=" * 60)

for name, status in results.items():

    print(f"{name}: {status}")

print("\nГЕНЕРАЦИЯ ЗАВЕРШЕНА!")