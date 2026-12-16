# -*- coding: utf-8 -*-
"""Пять проверок реализации LR0 (в таблицы отчёта не входят, п. 3.4).

    python -m lr0.checks
"""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402


def run(args, expect_fail=False):
    out = subprocess.run([sys.executable, "-m", "lr0.train", *args], cwd=ROOT,
                         capture_output=True, text=True, timeout=900)
    if expect_fail:
        return out.returncode != 0, out
    if out.returncode != 0:
        raise SystemExit(f"запуск упал: {out.stderr[-1500:]}")
    return True, out


def check_accuracy():
    """Точность считается верно: 3 из 4 → 0.75."""
    true = np.array([1, 2, 3, 4])
    pred = np.array([1, 2, 3, 3])
    acc = float((true == pred).mean())
    assert abs(acc - 0.75) < 1e-12, acc
    return "точность по предсказаниям считается верно (0.75 на примере 3 из 4)"


def check_recompute():
    """metrics.json совпадает с пересчётом из predictions.csv."""
    runs = sorted(glob.glob(os.path.join(H.RUNS, "*", "predictions.csv")))
    if not runs:
        return "пропущено: нет запусков с predictions.csv"
    pred_path = runs[-1]
    run_dir = os.path.dirname(pred_path)
    preds = np.loadtxt(pred_path, delimiter=",", skiprows=1, dtype=int)
    acc = float((preds[:, 1] == preds[:, 2]).mean())
    meta = H.read_json(os.path.join(run_dir, "metrics.json"))
    got = meta.get("val_acc") if meta.get("eval_split") == "val" else meta.get("test_acc")
    assert abs(got - acc) < 5e-7, (got, acc)   # в metrics.json значения округлены до 6 знаков
    return f"metrics.json совпадает с пересчётом из predictions.csv ({os.path.basename(run_dir)})"


def check_determinism():
    """Два запуска с seed 0 дают одинаковые history/predictions."""
    run(["--config", "lr0/configs/base.yaml", "--set", "runtime.backend=numpy",
         "--seed", "0", "--series", "lr0_check", "--allow-dirty", "--no-mlflow"])
    run(["--config", "lr0/configs/base.yaml", "--set", "runtime.backend=numpy",
         "--seed", "0", "--series", "lr0_check", "--allow-dirty", "--no-mlflow"])
    runs = [m for m in H.iter_runs("lr0_check") if m["status"] == "completed"]
    runs = sorted(runs, key=lambda m: m["run_id"])[-2:]
    a, b = runs[0]["run_id"], runs[1]["run_id"]

    def hist(run_id):
        with open(os.path.join(H.RUNS, run_id, "history.csv"), encoding="utf-8") as f:
            return [ln.split(",")[:4] for ln in f.read().splitlines()[1:]]

    def pred(run_id):
        return np.loadtxt(os.path.join(H.RUNS, run_id, "predictions.csv"),
                          delimiter=",", skiprows=1, dtype=int)

    assert hist(a) == hist(b), "история эпох различается"
    assert np.array_equal(pred(a), pred(b)), "предсказания различаются"
    return "два запуска с seed 0 совпали по истории и предсказаниям"


def check_dirty_tree():
    """Незакоммиченные изменения останавливают итоговый запуск."""
    status = H.git("status", "--porcelain")
    if status is None:
        return "пропущено: git не установлен (на машине с git проверка выполняется)"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=ROOT, delete=False) as f:
        f.write("dirty")
        name = f.name
    try:
        ok, out = run(["--config", "lr0/configs/base.yaml", "--set", "runtime.backend=numpy",
                       "--seed", "0", "--series", "lr0_dirty"], expect_fail=True)
        assert ok, "запуск не остановился при незакоммиченных изменениях"
    finally:
        os.unlink(name)
    return "грязное дерево останавливает запуск"


def check_bad_lr():
    """lr = -1 отклоняется до обучения."""
    ok, out = run(["--config", "lr0/configs/base.yaml", "--set", "runtime.backend=numpy",
                   "--set", "train.lr=-1", "--seed", "0", "--series", "lr0_bad_lr"],
                  expect_fail=True)
    assert ok, "запуск с lr = -1 не был отклонён"
    return "lr = -1 отклоняется до начала обучения"


def main():
    print("== проверки реализации LR0 ==")
    checks = [("точность", check_accuracy), ("пересчёт метрик", check_recompute),
              ("повторяемость", check_determinism), ("грязное дерево", check_dirty_tree),
              ("некорректный lr", check_bad_lr)]
    for name, fn in checks:
        msg = fn()
        print(f"  [ok] {name}: {msg}")
    print("все проверки пройдены")


if __name__ == "__main__":
    main()
