# -*- coding: utf-8 -*-
"""LR0: обучение и оценка одной конфигурации.

Запуск:
    python -m lr0.train --config lr0/configs/base.yaml
    python -m lr0.train --config lr0/configs/base.yaml --seed 3
    python -m lr0.train --config lr0/configs/best.yaml --seed 101 --eval-test
    python -m lr0.train --config lr0/configs/base.yaml --set train.lr=0.01 --set runtime.backend=numpy
"""
import argparse
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from common import config as cfgmod  # noqa: E402
from lr0 import data as D  # noqa: E402
from lr0 import model as M  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LR0: один запуск обучения MLP")
    p.add_argument("--config", default="lr0/configs/base.yaml")
    p.add_argument("--seed", type=int, default=None, help="переопределяет seed из конфигурации")
    p.add_argument("--eval-test", action="store_true", help="оценить на отложенной части test")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="переопределить параметр конфигурации, например train.lr=0.01")
    p.add_argument("--series", default=None, help="имя серии для отчёта и MLflow")
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--allow-dirty", action="store_true", help="разрешить запуск с грязным деревом")
    return p.parse_args(argv)


def load_config(path, overrides):
    cfg = cfgmod.load(os.path.join(H.ROOT, path) if not os.path.isabs(path) else path)
    for item in overrides:
        key, _, value = item.partition("=")
        if not _:
            raise SystemExit(f"ожидалось KEY=VALUE, получено {item!r}")
        cfgmod.set_by_path(cfg, key.strip(), value.strip())
    return cfg


def set_seeds(seed, backend="torch", num_threads=1):
    random.seed(seed)
    np.random.seed(seed)
    if backend == "torch":
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(int(num_threads))
        torch.use_deterministic_algorithms(True)


def evaluate(model, X, y):
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    acc = float((pred == y).mean())
    loss = float(-np.log(np.maximum(proba[np.arange(len(y)), y], 1e-12)).mean())
    return acc, loss, pred


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    cfg["seed"] = seed
    series = args.series or str(cfg.get("experiment", "lr0"))
    backend = str(cfg.get("runtime", {}).get("backend", "torch"))

    if backend == "torch":
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit(
                "PyTorch не установлен. Для итоговых запусков установите его:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "Либо запустите проверку на запасном бэкенде: --set runtime.backend=numpy")
    if seed < 0:
        raise SystemExit(f"seed не может быть отрицательным: {seed}")
    if float(cfg["train"]["lr"]) <= 0:
        raise SystemExit(f"lr должен быть > 0, получено {cfg['train']['lr']}")

    git_info = H.require_clean_tree() if not args.allow_dirty else {"commit": None, "dirty": True}

    X, y, split = D.load_split(int(cfg.get("split_seed", 0)))
    Xtr, ytr = X[split["train"]], y[split["train"]]
    Xva, yva = X[split["val"]], y[split["val"]]
    Xte, yte = X[split["test"]], y[split["test"]]

    run = H.Run(series=series, config=cfg, seed=seed, git_info=git_info,
                data_hashes={"split.json": D.split_hash()},
                extra_meta={"backend": backend,
                            "split_counts": {k: int(len(v)) for k, v in split.items()}})
    mlt = H.MLflow("lr0", enabled=not args.no_mlflow)

    set_seeds(seed, backend, cfg.get("runtime", {}).get("num_threads", 1))
    params = {**cfg["model"], **cfg["train"], "backend": backend}
    model = M.build(params, X.shape[1], 10, seed)
    batch = int(cfg["train"]["batch_size"])
    epochs = int(cfg["train"]["epochs"])

    with mlt.start(run_name=run.run_id, tags={"series": series, "seed": str(seed),
                                              "backend": backend}) as mr:
        if mlt.enabled:
            mr.log_params({"experiment": series, "seed": seed, **{f"model.{k}": v for k, v in cfg["model"].items()},
                           **{f"train.{k}": v for k, v in cfg["train"].items()},
                           "runtime.backend": backend, "split_seed": cfg.get("split_seed")})
        try:
            t0 = time.perf_counter()
            history = []
            for epoch in range(1, epochs + 1):
                order = model.epoch_order(len(Xtr))
                total, seen = 0.0, 0
                for i in range(0, len(Xtr), batch):
                    idx = order[i:i + batch]
                    total += model.step(Xtr[idx], ytr[idx]) * len(idx)
                    seen += len(idx)
                train_loss = total / seen
                val_acc, val_loss, _ = evaluate(model, Xva, yva)
                history.append({"epoch": epoch, "train_loss": train_loss,
                                "val_loss": val_loss, "val_acc": val_acc})
                run.append_csv("history.csv",
                               ["epoch", "train_loss", "val_loss", "val_acc", "seconds"],
                               [epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                f"{val_acc:.6f}", f"{time.perf_counter() - t0:.3f}"])
                if mlt.enabled:
                    mr.log_metric("val_acc", val_acc, step=epoch)
                    mr.log_metric("train_loss", train_loss, step=epoch)
            train_time = time.perf_counter() - t0

            eval_on = "test" if args.eval_test else "val"
            Xe, ye = (Xte, yte) if args.eval_test else (Xva, yva)
            acc, loss, pred = evaluate(model, Xe, ye)
            with open(run.path("predictions.csv"), "w", encoding="utf-8") as f:
                f.write("index,y_true,y_pred\n")
                for i, (t, p) in enumerate(zip(ye, pred)):
                    f.write(f"{i},{int(t)},{int(p)}\n")

            # метрики пересчитываются из файлов, а не берутся из памяти (Правила, п. 4.2)
            preds = np.loadtxt(run.path("predictions.csv"), delimiter=",", skiprows=1, dtype=int)
            acc_file = float((preds[:, 1] == preds[:, 2]).mean())
            last = history[-1]
            metrics = {
                "val_acc": round(float(last["val_acc"]), 6),
                "val_loss": round(float(last["val_loss"]), 6),
                "train_loss": round(float(last["train_loss"]), 6),
                "best_val_acc": round(float(max(h["val_acc"] for h in history)), 6),
                "best_epoch": int(max(history, key=lambda h: h["val_acc"])["epoch"]),
                "epochs": epochs,
                "train_time_sec": round(train_time, 3),
                "eval_split": eval_on,
                f"{eval_on}_acc": round(acc_file, 6),
                f"{eval_on}_loss": round(loss, 6),
                "n_eval": int(len(ye)),
            }
            H.write_json(run.path("metrics.json"), metrics)
            run.complete(metrics)
            if mlt.enabled:
                mr.log_metrics({k: v for k, v in metrics.items()
                                if isinstance(v, (int, float))})
                for name in ("history.csv", "predictions.csv", "metrics.json", "config.yaml",
                             "metadata.json"):
                    mr.log_artifact(run.path(name))
            print(f"[lr0] {run.run_id}")
            print(f"      backend={backend} seed={seed} "
                  f"val_acc={metrics['val_acc']:.4f} "
                  f"{eval_on}_acc={metrics[f'{eval_on}_acc']:.4f} "
                  f"time={train_time:.1f}s")
            print(f"      каталог: runs/{run.run_id}/")
            return 0
        except Exception as exc:  # фиксируем падение и трейсбек (Правила, п. 4.2)
            run.fail(exc)
            if mlt.enabled:
                mr.set_tag("state", "failed")
            raise


if __name__ == "__main__":
    sys.exit(main())
