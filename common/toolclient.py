# -*- coding: utf-8 -*-
"""OpenAI-совместимый клиент с поддержкой tool_calls (без внешних SDK).

    ChatClient(base_url, model).chat(messages, tools=..., tool_choice=..., max_tokens=1024)
Возвращает dict: content, tool_calls, usage, latency.
"""
import json
import os
import time
import urllib.error
import urllib.request


class ChatError(RuntimeError):
    pass


class ChatClient:
    def __init__(self, base_url=None, model=None, api_key=None, timeout=300):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "deepseek-chat")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        self.timeout = timeout
        self.calls = 0

    def chat(self, messages, tools=None, tool_choice=None, max_tokens=1024, temperature=0.0,
             response_format=None):
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        t0 = time.perf_counter()
        self.calls += 1
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "ignore")[:500]
            raise ChatError(f"HTTP {exc.code}: {body}")
        except Exception as exc:
            raise ChatError(str(exc))
        latency = time.perf_counter() - t0
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        usage = data.get("usage") or {}
        return {"content": msg.get("content"),
                "tool_calls": msg.get("tool_calls") or [],
                "usage": {"prompt_tokens": usage.get("prompt_tokens", 0),
                          "completion_tokens": usage.get("completion_tokens", 0)},
                "latency": latency}
