# -*- coding: utf-8 -*-
"""Локальный OpenAI-совместимый заглушечный сервер для проверки каркаса LR1.

Нужен, когда нет доступа к настоящей модели: воспроизводит формат
/v1/chat/completions (включая потоковый режим) и заданные задержки,
чтобы проверить клиент, замеры и сборку отчёта.

    python -m lr1.stub_server --port 8001 --base-ms 40 --token-ms 25 --workers 4

Параметры имитируют сервер: `--base-ms` — время до первого токена,
`--token-ms` — время на каждый следующий токен, `--workers` — сколько
запросов сервер обрабатывает одновременно (остальные ждут в очереди).
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SEM = None
ARGS = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            body = json.dumps({"data": [{"id": ARGS.model}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        stream = bool(payload.get("stream"))
        # сколько «токенов» сгенерировать: как max_tokens, но не больше 64
        n_tokens = min(int(payload.get("max_tokens") or 32), 64)
        with SEM:                      # ограничение параллелизма сервера
            time.sleep(ARGS.base_ms / 1000.0)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for i in range(n_tokens):
                    chunk = {"choices": [{"delta": {"content": f"т{i} "}}]}
                    data = f"data: {json.dumps(chunk)}\n\n".encode()
                    self._write_chunk(data)
                    time.sleep(ARGS.token_ms / 1000.0)
                self._write_chunk(b"data: [DONE]\n\n")
                self._write_chunk(b"")
            else:
                time.sleep(ARGS.token_ms / 1000.0 * n_tokens)
                body = json.dumps({
                    "choices": [{"message": {"content": "ok " * n_tokens}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": n_tokens},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    def _write_chunk(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()


def serve(port=8001, base_ms=40, token_ms=25, workers=4, model="stub-model"):
    global SEM, ARGS
    ARGS = argparse.Namespace(port=port, base_ms=base_ms, token_ms=token_ms,
                              workers=workers, model=model)
    SEM = threading.Semaphore(workers)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[stub] http://127.0.0.1:{port}/v1  model={model} "
          f"base={base_ms}ms token={token_ms}ms workers={workers}")
    srv.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--base-ms", type=int, default=40)
    p.add_argument("--token-ms", type=int, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default="stub-model")
    a = p.parse_args()
    serve(a.port, a.base_ms, a.token_ms, a.workers, a.model)
