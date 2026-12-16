import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# -*- coding: utf-8 -*-
"""Данные LR0: load_digits, стратифицированное разбиение 1077 / 360 / 360.

Разбиение хранится в data/split.json (индексы), проверяется по SHA-256,
сведения о наборе — в data/manifest.json (Правила, п. 5).
"""
import os

import numpy as np

from common import harness as H


DATA = os.path.join(H.ROOT, "data")
SPLIT = os.path.join(DATA, "split.json")
MANIFEST = os.path.join(DATA, "manifest.json")


def _load_digits():
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def ensure_split(split_seed=0, force=False):
    """Создаёт (или проверяет) разбиение. Возвращает (X, y, dict индексов)."""
    from sklearn.model_selection import train_test_split

    X, y = _load_digits()
    if os.path.exists(SPLIT) and not force:
        split = H.read_json(SPLIT)
        if split.get("split_seed") == split_seed:
            return X, y, check_split(X, y, split)[0]

    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=split_seed)
    train, val = train_test_split(rest, test_size=0.25, stratify=y[rest],
                                  random_state=split_seed)
    split = {
        "source": "sklearn.datasets.load_digits",
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "split_seed": split_seed,
        "counts": {"train": int(len(train)), "val": int(len(val)), "test": int(len(test))},
        "indices": {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()},
        "class_balance": {name: np.bincount(y[ind], minlength=10).tolist()
                          for name, ind in (("train", train), ("val", val), ("test", test))},
    }
    os.makedirs(DATA, exist_ok=True)
    H.write_json(SPLIT, split)
    H.write_json(MANIFEST, {
        "dataset": "digits (8x8, 64 признака, значения 0..16)",
        "source": "scikit-learn load_digits",
        "version": H.env_versions().get("sklearn"),
        "rule": "стратифицированное разбиение: test 20%, затем val 25% остатка",
        "split_seed": split_seed,
        "counts": split["counts"],
        "sha256": {os.path.basename(SPLIT): H.sha256_file(SPLIT)},
    })
    return X, y, split


def check_split(X, y, split):
    """Проверка: части не пересекаются, сумма 1797, в каждой все 10 классов."""
    tr, va, te = (np.array(split["indices"][k]) for k in ("train", "val", "test"))
    problems = []
    if len(tr) + len(va) + len(te) != len(y):
        problems.append("сумма частей не равна числу объектов")
    if len(set(tr) & set(va)) or len(set(tr) & set(te)) or len(set(va) & set(te)):
        problems.append("части пересекаются")
    for name, ind in (("train", tr), ("val", va), ("test", te)):
        if len(np.unique(y[ind])) != 10:
            problems.append(f"в части {name} не все 10 классов")
    if problems:
        raise SystemExit("Разбиение некорректно: " + "; ".join(problems))
    return split, problems


def load_split(split_seed=0):
    X, y, split = ensure_split(split_seed)
    return X, y, {k: np.array(v) for k, v in split["indices"].items()}


def split_hash():
    return H.sha256_file(SPLIT) if os.path.exists(SPLIT) else None
