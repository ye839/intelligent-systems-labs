# -*- coding: utf-8 -*-
"""Минимальный клиент OpenAI-совместимого API без внешних зависимостей.

Поддерживает chat/completions (в том числе потоковый режим) и считает
клиентское время: общую задержку и время до первого токена (TTFT).
"""
import json
import os
import time
import urllib.error
import urllib.request


class OpenAIError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url, model, api_key=None, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        self.timeout = timeout

    # ---------- служебное ----------
    def _headers(self, stream):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h["Accept"] = "text/event-stream" if stream else "application/json"
        return h

    def _request(self, payload):
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(payload.get("stream", False)),
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    # ---------- запросы ----------
    def chat(self, messages, max_tokens=64, temperature=0.0, stream=True):
        """Один запрос. Возвращает задержку, TTFT, токены и текст ответа."""
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        t0 = time.perf_counter()
        if not stream:
            with self._request(payload) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            latency = time.perf_counter() - t0
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            return {"latency": latency, "ttft": None, "text": text,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "ok": True, "error": None}

        ttft, chunks, text_parts = None, 0, []
        with self._request(payload) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    text_parts.append(delta["content"])
        latency = time.perf_counter() - t0
        return {"latency": latency, "ttft": ttft, "text": "".join(text_parts),
                "prompt_tokens": None, "completion_tokens": chunks,
                "ok": True, "error": None}

    def safe_chat(self, messages, **kw):
        try:
            return self.chat(messages, **kw)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            return {"latency": None, "ttft": None, "text": "", "prompt_tokens": None,
                    "completion_tokens": None, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def health(self):
        """Проверка, что сервер отвечает: короткий запрос без стриминга."""
        res = self.safe_chat([{"role": "user", "content": "ping"}], max_tokens=1, stream=False)
        return res["ok"], res.get("error")
