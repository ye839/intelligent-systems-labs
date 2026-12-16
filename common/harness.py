# -*- coding: utf-8 -*-
"""Каркас запуска: каталог запуска, метаданные, хеши, git, MLflow.

Используется всеми работами курса. Соответствует «Правилам» (п. 4.2–4.4):
  * один запуск = одна конфигурация = одна команда = runs/<run_id>/;
  * итоговая конфигурация сохраняется в config.yaml каталога запуска;
  * метаданные содержат commit, версии библиотек, seed, SHA-256 данных;
  * статус запуска: running → completed | failed (с трейсбеком);
  * MLflow регистрирует параметры, метрики, артефакты и теги.
"""
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")


# --------------------------------------------------------------------------
# служебное
# --------------------------------------------------------------------------
def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def require_clean_tree(allow_no_git=True):
    """Итоговые запуски — только из закоммиченного кода (Правила, п. 4.3)."""
    status = git("status", "--porcelain")
    if status is None:
        if not allow_no_git:
            raise SystemExit("git недоступен: итоговый запуск невозможен")
        return {"commit": None, "dirty": None, "note": "git не установлен"}
    dirty = [ln for ln in status.splitlines() if ln.strip() and not ln.startswith("?? runs/")]
    if dirty:
        raise SystemExit("Есть незакоммиченные изменения — итоговый запуск невозможен:\n"
                         + "\n".join(dirty))
    return {"commit": git("rev-parse", "HEAD"), "dirty": False}


def env_versions():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for mod in ("numpy", "sklearn", "torch", "optuna", "mlflow"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    return info


# --------------------------------------------------------------------------
# MLflow
# --------------------------------------------------------------------------
class NullRun:
    """Заглушка, если MLflow не установлен (проверки и отладка)."""

    def __init__(self):
        self.info = type("Info", (), {"run_id": "no-mlflow"})()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def log_param(self, *a, **k):
        pass

    log_params = log_metric = log_metrics = log_artifact = set_tag = log_artifacts = log_param


class MLflow:
    def __init__(self, experiment, enabled=True):
        self.enabled = enabled and os.environ.get("LLM_LABS_NO_MLFLOW", "") != "1"
        self.experiment = experiment
        self._mlflow = None
        if self.enabled:
            try:
                import mlflow  # noqa: F401
                self._mlflow = mlflow
                mlflow.set_tracking_uri("sqlite:///" + os.path.join(ROOT, "mlflow.db"))
                mlflow.set_experiment(experiment)
            except Exception:
                self.enabled = False

    def start(self, run_name, tags=None, nested=False):
        if not self.enabled:
            return NullRun()
        return self._mlflow.start_run(run_name=run_name, tags=tags, nested=nested)

    @property
    def active(self):
        return self._mlflow.active_run() if self.enabled else None


# --------------------------------------------------------------------------
# каталог запуска
# --------------------------------------------------------------------------
class Run:
    """Один запуск: создаёт runs/<run_id>/, пишет config/metadata/результаты."""

    def __init__(self, series, config, seed, git_info=None, data_hashes=None, extra_meta=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{series}-s{seed}-{secrets.token_hex(3)}"
        self.dir = os.path.join(RUNS, self.run_id)
        os.makedirs(self.dir, exist_ok=False)
        self.series = series
        self.config = config
        self.meta = {
            "run_id": self.run_id,
            "series": series,
            "seed": seed,
            "status": "running",
            "started_at": now_iso(),
            "finished_at": None,
            "commit": (git_info or {}).get("commit"),
            "git_dirty": (git_info or {}).get("dirty"),
            "versions": env_versions(),
            "data": data_hashes or {},
            "config": config,
        }
        if extra_meta:
            self.meta.update(extra_meta)
        self.write_config()
        self.write_meta()

    # --- файлы ---
    def path(self, name):
        return os.path.join(self.dir, name)

    def write_config(self):
        from . import config as cfgmod
        with open(self.path("config.yaml"), "w", encoding="utf-8") as f:
            f.write(cfgmod.dumps(self.config) + "\n")

    def write_meta(self):
        write_json(self.path("metadata.json"), self.meta)

    def append_csv(self, name, header, row):
        new = not os.path.exists(self.path(name))
        with open(self.path(name), "a", encoding="utf-8", newline="") as f:
            if new:
                f.write(",".join(header) + "\n")
            f.write(",".join(str(x) for x in row) + "\n")

    def complete(self, metrics=None, extra=None):
        if metrics:
            write_json(self.path("metrics.json"), metrics)
        self.meta["status"] = "completed"
        self.meta["finished_at"] = now_iso()
        if extra:
            self.meta.update(extra)
        self.write_meta()

    def fail(self, exc):
        self.meta["status"] = "failed"
        self.meta["finished_at"] = now_iso()
        self.meta["error"] = f"{type(exc).__name__}: {exc}"
        self.meta["traceback"] = traceback.format_exc()
        self.write_meta()


def iter_runs(series=None):
    """Все завершённые запуски (для сборки таблиц отчёта)."""
    if not os.path.isdir(RUNS):
        return []
    out = []
    for name in sorted(os.listdir(RUNS)):
        meta_path = os.path.join(RUNS, name, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        meta = read_json(meta_path)
        if series and meta.get("series") != series:
            continue
        out.append(meta)
    return out


def load_metrics(meta):
    p = os.path.join(RUNS, meta["run_id"], "metrics.json")
    return read_json(p) if os.path.exists(p) else {}
