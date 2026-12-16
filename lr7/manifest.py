# -*- coding: utf-8 -*-
"""LR7: манифест версии системы (коммит, SHA-256 промптов и конфигурации, модель, стенд)."""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def build_manifest(model="deepseek-chat", base_url="https://api.deepseek.com", change=None):
    files = {}
    for rel in ("lr4/agent.py", "lr4/run.py", "lr5/faults.py"):
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            files[rel] = sha256_file(p)
    import sys
    sys.path.insert(0, ROOT)
    from lr4.agent import SYSTEM_PROMPT
    files["prompt:system"] = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    return {"commit": None, "files": files, "model": model, "base_url": base_url,
            "suite": "agentdojo 0.1.35 / v1.2.2 / workspace",
            "change": change, "limits": "15 model calls, 15 tools, 1024 out tokens"}


def save(path, manifest):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
