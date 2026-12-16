# -*- coding: utf-8 -*-
"""Локальный OpenAI-совместимый сервер на transformers (без Ollama).

    python -m lr1.local_server --port 8012 --model Qwen/Qwen2.5-0.5B-Instruct

Поддерживает /v1/models и /v1/chat/completions (stream=true/false).
Нужен, чтобы измерить LR1 на настоящей модели, когда Ollama недоступна.
"""
import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_model(name, threads=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.eval()
    return tok, model, torch


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "lr1-local/1.0"
    tok = None
    model = None
    torch = None
    model_name = "local"

    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._json({"object": "list",
                        "data": [{"id": self.model_name, "object": "model",
                                  "owned_by": "local"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._json({"error": "not found"}, 404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        messages = req.get("messages") or []
        max_new = int(req.get("max_tokens") or 64)
        stream = bool(req.get("stream"))
        temperature = float(req.get("temperature") or 0.0)

        prompt = self.tok.apply_chat_template(messages, tokenize=False,
                                              add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        cid = "chatcmpl-" + uuid.uuid4().hex[:12]
        created = int(time.time())

        if stream:
            from transformers import TextIteratorStreamer
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True,
                                            skip_special_tokens=True)
            kwargs = dict(**inputs, max_new_tokens=max_new,
                          do_sample=temperature > 0,
                          temperature=max(temperature, 1e-5) if temperature > 0 else None,
                          streamer=streamer)
            if kwargs["temperature"] is None:
                kwargs.pop("temperature")

            def run():
                with self.torch.no_grad():
                    self.model.generate(**kwargs)

            threading.Thread(target=run, daemon=True).start()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for piece in streamer:
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created,
                         "model": self.model_name,
                         "choices": [{"index": 0, "delta": {"content": piece},
                                      "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
            end = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": self.model_name,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(end)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return

        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new,
                                      do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5) if temperature > 0 else None) \
                if temperature > 0 else self.model.generate(**inputs, max_new_tokens=max_new,
                                                            do_sample=False)
        gen = out[0][prompt_tokens:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        self._json({"id": cid, "object": "chat.completion", "created": created,
                    "model": self.model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens,
                              "completion_tokens": int(gen.shape[0]),
                              "total_tokens": prompt_tokens + int(gen.shape[0])}})


def main(argv=None):
    p = argparse.ArgumentParser(description="LR1: локальный сервер модели")
    p.add_argument("--port", type=int, default=8012)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default=os.environ.get("LR1_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args(argv)

    print(f"[lr1] загружаю {a.model} ...", flush=True)
    tok, model, torch = load_model(a.model, a.threads)
    Handler.tok, Handler.model, Handler.torch, Handler.model_name = tok, model, torch, a.model
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"[lr1] сервер на http://{a.host}:{a.port}/v1 (модель {a.model})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
