# -*- coding: utf-8 -*-
"""Логирует в MLflow кривые обучения LR0: history.csv каждого запуска -> метрики по эпохам.

    python tools/log_mlflow_lr0_curves.py

Эксперимент "intelligent-systems/lr0-curves": по одному MLflow-run на каждый запуск LR0
(train_loss, val_loss, val_acc по шагам = эпохам), плюс параметры конфига и history.csv.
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

TRACKING = "sqlite:///" + os.path.join(ROOT, "mlflow.db").replace("\\", "/")
mlflow.set_tracking_uri(TRACKING)
client = mlflow.tracking.MlflowClient()

EXP_NAME = "intelligent-systems/lr0-curves"
exp = client.get_experiment_by_name(EXP_NAME)
exp_id = exp.experiment_id if exp else client.create_experiment(
    EXP_NAME, artifact_location="file:" + os.path.join(ROOT, "mlruns", "lr0-curves").replace("\\", "/"))
print("experiment:", EXP_NAME, "id", exp_id)

runs = sorted(glob.glob(os.path.join(ROOT, "runs", "*")))
n_logged = 0
for run_dir in runs:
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

    run = client.create_run(exp_id, run_name=f"{series} s{seed}",
                            tags={"lab": "lr0", "source_run": os.path.basename(run_dir),
                                  "series": series})
    rid = run.info.run_id
    for tk, tv in (("lab", "lr0"), ("source_run", os.path.basename(run_dir)),
                   ("series", series), ("backend", str(runtime.get("backend", "")))):
        client.set_tag(rid, tk, tv)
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
    metrics = []
    ts = int(time.time() * 1000)
    with open(hist, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(row.get("epoch") or 0)
            for key in ("train_loss", "val_loss", "val_acc"):
                if row.get(key) not in (None, ""):
                    metrics.append(Metric(key, float(row[key]), ts, step))
    client.log_batch(rid, metrics=metrics, params=params)
    client.log_artifact(rid, hist)
    client.set_terminated(rid, status="FINISHED")
    n_logged += 1

print("записано MLflow-runs:", n_logged)
