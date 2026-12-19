"""Локальный сервис хранит модели между вызовами C из разных процессов D."""

from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from uuid import uuid4


@contextmanager
def serve(engine, data_directory):
    directory = Path(data_directory) / "search"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, code, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self.respond(404, {"error": "Неизвестный путь."})
                return
            self.respond(200, dict(engine.catalog.summary, mode=engine.config["mode"]))

        def do_POST(self):
            if self.path != "/retrieve":
                self.respond(404, {"error": "Неизвестный путь."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Неверный размер поискового запроса.")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Ожидался объект с query и top_k.")
                result = engine.best(request.get("query"), request.get("top_k", 8))
                context = engine.catalog.context(result, request.get("top_k", 8))
                directory.mkdir(parents=True, exist_ok=True)
                trace = directory / (uuid4().hex + ".json")
                record = {"created_at": datetime.now(timezone.utc).isoformat(), "search": result,
                          "context_ids": [c["id"] for c in context["hits"]],
                          "related_ids": [c["id"] for c in context["context_chunks"]]}
                trace.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                context["retrieval"]["trace_file"] = str(trace.resolve())
            except (ValueError, TypeError, KeyError) as exc:
                self.respond(400, {"error": str(exc)})
            except Exception as exc:
                self.respond(500, {"error": f"{type(exc).__name__}. {exc}"})
            else:
                self.respond(200, context)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        httpd.daemon_threads = True
        thread = Thread(target=lambda: httpd.serve_forever(poll_interval=0.05), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}"
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
