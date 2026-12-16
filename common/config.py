# -*- coding: utf-8 -*-
"""Минимальный разбор YAML-конфигураций без внешних зависимостей.

Поддерживается подмножество, достаточное для конфигов курса:
вложенные словари по отступам, скаляры (int/float/bool/str), комментарии `#`,
однострочные списки `[a, b]` и однострочные словари `{a: 1, b: 2}`.
"""
import ast


def _scalar(text):
    text = text.strip()
    if text == "":
        return None
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", "~"):
        return None
    if text.startswith("[") or text.startswith("{"):
        try:
            return ast.literal_eval(text)
        except Exception:
            return text
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    return text


def loads(text):
    text = text.lstrip("\ufeff")          # Notepad и PowerShell могут добавить BOM
    root = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"не разобрана строка конфигурации: {raw!r}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        key = key.strip()
        if value.strip() == "":
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _scalar(value)
    return root


def load(path):
    with open(path, encoding="utf-8") as f:
        return loads(f.read())


def dumps(obj, indent=0):
    """Обратная запись (для config.yaml в каталоге запуска)."""
    lines = []
    pad = "  " * indent
    for key, value in obj.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.append(dumps(value, indent + 1))
        else:
            lines.append(f"{pad}{key}: {value!r}" if isinstance(value, str) else f"{pad}{key}: {value}")
    return "\n".join(lines)


def merge(*dicts):
    """Глубокое слияние словарей (последний побеждает)."""
    out = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out[k] = v
    return out


def set_by_path(cfg, path, value):
    node = cfg
    keys = path.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = _scalar(str(value))
    return cfg
