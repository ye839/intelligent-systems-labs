# -*- coding: utf-8 -*-
"""MLflow: кривые обучения LR0.

- 161 запуск LR0 -> отдельный эксперимент "intelligent-systems/lr0-curves"
  (чтобы основной эксперимент intelligent-systems оставался из 9 сводных run'ов);
- в сводный run "lr0" основного эксперимента пишутся кривые базовой конфигурации
  (seed 1), если их там ещё нет.

    python tools/log_mlflow_lr0_curves.py
"""
import csv
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import mlflow  # noqa: E402
from mlflow.entities import Metric, Param  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

TRACKING = "sqlite:///" + os.path.join(ROOT, "mlflow.db").replace("\\", "/")
mlflow.set_tracking_uri(TRACKING)
client = MlflowClient()

MAIN = "intelligent-systems"
CURVES = "intelligent-systems/lr0-curves"

exp = client.get_experiment_by_name(MAIN)
if exp is None:
    raise SystemExit("нет эксперимента intelligent-systems — сначала tools/log_mlflow.py")
curve_exp = client.get_experiment_by_name(CURVES)
if curve_exp is None:
    curve_exp = client.create_experiment(
        CURVES, artifact_location="file:" + os.path.join(ROOT, "mlruns", "lr0-curves").replace("\\", "/"))
curve_id = curve_exp.experiment_id

# идемпотентность: удалить прежние curve-runs в этом эксперименте
old = client.search_runs([curve_id], filter_string="tags.lr0_curve = '1'", max_results=1000)
for r in old:
    client.delete_run(r.info.run_id)
if old:
    print("удалены прежние curve-runs:", len(old))


def read_history(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(row.get("epoch") or 0)
            for key in ("train_loss", "val_loss", "val_acc"):
                if row.get(key) not in (None, ""):
                    out.append(Metric(key, float(row[key]), int(time.time() * 1000), step))
    return out


n_logged = 0
for run_dir in sorted(glob.glob(os.path.join(ROOT, "runs", "*"))):
    hist = os.path.join(run_dir, "history.csv")
    if not os.path.exists(hist) or "lr0" not in os.path.basename(run_dir):
        continue
    meta_path = os.path.join(run_dir, "metadata.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    cfg = meta.get("config") or {}
    series = meta.get("series") or "lr0"
    seed = meta.get("seed", 0)
    model = cfg.get("model") or {}
    train = cfg.get("train") or {}
    runtime = cfg.get("runtime") or {}

    run = client.create_run(curve_id, run_name=f"{series} s{seed}",
                            tags={"lab": "lr0", "lr0_curve": "1", "series": series,
                                  "source_run": os.path.basename(run_dir)})
    rid = run.info.run_id
    client.set_tag(rid, "backend", str(runtime.get("backend", "")))
    params = [Param("series", series), Param("seed", str(seed)),
              Param("backend", str(runtime.get("backend", ""))),
              Param("lr", str(train.get("lr", ""))),
              Param("weight_decay", str(train.get("weight_decay", ""))),
              Param("batch_size", str(train.get("batch_size", ""))),
              Param("epochs", str(train.get("epochs", ""))),
              Param("n_layers", str(model.get("n_layers", ""))),
              Param("hidden", str(model.get("hidden", ""))),
              Param("dropout", str(model.get("dropout", ""))),
              Param("split_seed", str(cfg.get("split_seed", "")))]
    client.log_batch(rid, metrics=read_history(hist), params=params)
    client.log_artifact(rid, hist)
    client.set_terminated(rid, status="FINISHED")
    n_logged += 1

# кривые базовой конфигурации (seed 1) — в сводный run "lr0" основного эксперимента
base_hist = os.path.join(ROOT, "runs", "20261211-230221-lr0_base_seeds-s1-f30441", "history.csv")
lr0_id = None
for r in client.search_runs([exp.experiment_id], filter_string="tags.lab = 'lr0'", max_results=500):
    if r.info.run_name == "lr0":
        lr0_id = r.info.run_id
        break
if lr0_id and os.path.exists(base_hist):
    have = client.get_metric_history(lr0_id, "val_acc")
    if len(have) < 30:
        client.log_batch(lr0_id, metrics=read_history(base_hist))
        client.set_tag(lr0_id, "curve_source", "lr0_base_seeds s1 (history.csv, шаг = эпоха)")
        print("кривые базовой конфигурации добавлены в run lr0:", lr0_id)
    else:
        print("в run lr0 уже есть кривые:", len(have), "точек")

print("записано curve-runs:", n_logged, "в эксперимент", CURVES)

# --- сводный run "lr0_best": лучший trial с кривой ---
best_path = os.path.join(ROOT, "reports", "lr0_search.json")
best_hist = os.path.join(ROOT, "runs", "20261212-104917-lr0_search-s0-93c50d", "history.csv")
if os.path.exists(best_path) and os.path.exists(best_hist):
    best = json.load(open(best_path, encoding="utf-8"))["best"]
    for r in client.search_runs([exp.experiment_id], filter_string="tags.best = '1'", max_results=100):
        client.delete_run(r.info.run_id)
    run = client.create_run(exp.experiment_id, run_name="lr0_best",
                            tags={"lab": "lr0", "best": "1", "trial": str(best["number"]),
                                  "source_run": "20261212-104917-lr0_search-s0-93c50d"})
    rid = run.info.run_id
    params = [Param("trial", str(best["number"])), Param("val_acc", str(best["val_acc"])),
              Param("lr", str(best["params"]["lr"])), Param("n_layers", str(best["params"]["n_layers"])),
              Param("hidden", str(best["params"]["hidden"])), Param("dropout", str(best["params"]["dropout"])),
              Param("weight_decay", str(best["params"]["weight_decay"])),
              Param("batch_size", str(best["params"]["batch_size"])),
              Param("epochs", "30"), Param("backend", "torch"), Param("split_seed", "0")]
    client.log_batch(rid, metrics=read_history(best_hist), params=params)
    client.log_artifact(rid, best_hist)
    client.log_artifact(rid, os.path.join(ROOT, "lr0", "configs", "best.yaml"))
    client.set_terminated(rid, status="FINISHED")
    print("создан сводный run lr0_best:", rid)
