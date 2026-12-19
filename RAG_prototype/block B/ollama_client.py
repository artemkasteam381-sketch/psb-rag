"""Реальный HTTP-клиент Ollama, без сторонних зависимостей."""

from dataclasses import dataclass
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


class OllamaError(RuntimeError):
    pass


class GenerationTruncated(OllamaError):
    pass


@dataclass(frozen=True)
class Settings:
    model: str = "qwen3.5:4b"
    base_url: str = "http://localhost:11434"
    timeout: float = 300
    num_ctx: int = 8192
    num_predict: int = 1536
    think: str = "off"

    def __post_init__(self):
        parts = urlsplit(self.base_url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.path not in {"", "/"} or parts.query or parts.fragment
                or parts.username or parts.password):
            raise ValueError("base_url должен иметь вид http://localhost:11434 без пути и учётных данных")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Нужно имя установленной модели")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout должен быть положительным конечным числом")
        if self.num_ctx < 2048 or not 128 <= self.num_predict < self.num_ctx - 512:
            raise ValueError("Нужно num_ctx >= 2048 и 128 <= num_predict < num_ctx - 512")
        if self.think not in {"off", "on", "default"}:
            raise ValueError("think: off, on или default")


def add_model_arguments(parser):
    parser.add_argument("--model", default=os.environ.get("QWEN_MODEL", "qwen3.5:4b"))
    parser.add_argument("--base-url", default=os.environ.get("QWEN_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--think", choices=["off", "on", "default"], default="off")


def settings_from_args(args):
    return Settings(model=args.model, base_url=args.base_url, timeout=args.timeout,
                    num_ctx=args.num_ctx, num_predict=args.num_predict, think=args.think)


class OllamaClient:
    def __init__(self, settings):
        self.settings = settings
        # Для локального сервера не используем HTTP_PROXY/VPN proxy из окружения.
        self.opener = build_opener(ProxyHandler({}))

    def _request(self, path, payload=None):
        request = Request(
            self.settings.base_url.rstrip("/") + path,
            data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with self.opener.open(request, timeout=self.settings.timeout) as response:
                raw = response.read(4 * 1024 * 1024 + 1)
            if len(raw) > 4 * 1024 * 1024:
                raise OllamaError("Ответ сервера слишком большой")
            result = json.loads(raw)
        except HTTPError as error:
            detail = error.read(600).decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {error.code}: {detail}. Проверь имя модели через ollama list.") from error
        except (URLError, TimeoutError, OSError) as error:
            raise OllamaError(
                "Нет ответа от Ollama. Открой приложение Ollama и проверь --base-url; "
                "если сервер ещё не запущен, выполни ollama serve в отдельном терминале."
            ) from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise OllamaError("Сервер вернул некорректный JSON") from error
        if not isinstance(result, dict):
            raise OllamaError("Сервер вернул неожиданный формат ответа")
        if result.get("error"):
            raise OllamaError("Ошибка Ollama: " + str(result["error"])[:600])
        return result

    def check(self):
        data = self._request("/api/tags")
        models = data.get("models")
        if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
            raise OllamaError("В /api/tags отсутствует список моделей")
        names = [model.get("name", "") for model in models]
        selected = self.settings.model
        aliases = {selected, selected + ":latest"} if ":" not in selected else {selected}
        return {"base_url": self.settings.base_url, "model": selected,
                "installed": any(name in aliases for name in names), "models": models}

    def chat(self, messages, schema):
        config = self.settings
        payload = {"model": config.model, "messages": messages, "format": schema,
                   "stream": False, "keep_alive": "5m",
                   "options": {"temperature": 0, "seed": 42, "num_ctx": config.num_ctx,
                               "num_predict": config.num_predict}}
        if config.think != "default":
            payload["think"] = config.think == "on"
        result = self._request("/api/chat", payload)
        if result.get("done_reason") == "length":
            raise GenerationTruncated("Ответ обрезан. Увеличь --num-predict; проверь также --num-ctx.")
        if result.get("done") is not True:
            raise OllamaError("Ollama не подтвердила завершение генерации")
        message = result.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise OllamaError("В ответе Ollama отсутствует message.content")
        return result
