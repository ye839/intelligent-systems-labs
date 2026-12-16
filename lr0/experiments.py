# -*- coding: utf-8 -*-
"""LR0: три эксперимента и сбор итогов.

    python -m lr0.experiments seeds     # повторяемость, 5 seed, разбор ошибок
    python -m lr0.experiments search    # поиск гиперпараметров (Optuna TPE или random)
    python -m lr0.experiments final     # честное сравнение base и best на seed 101..105

Каждый запуск — отдельный процесс `python -m lr0.train`, как требует «Правила».
Итоги складываются в reports/lr0_*.json и используются сборщиком отчёта.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from common import config as cfgmod  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")
SEARCH_SPACE = {
    "train.lr": ("log", 1e-4, 1e-1),
    "model.n_layers": ("int", 1, 3),
    "model.hidden": ("logint", 32, 512),
    "model.dropout": ("float", 0.0, 0.5),
    "train.weight_decay": ("log", 1e-6, 1e-2),
    "train.batch_size": ("choice", [32, 64, 128]),
}


def py():
    return sys.executable


def newest_run(series, seed):
    runs = [m for m in H.iter_runs(series) if m.get("seed") == seed]
    return max(runs, key=lambda m: m["run_id"]) if runs else None


def run_train(config, series, seed, sets=(), eval_test=False, timeout=900, backend=None):
    cmd = [py(), "-m", "lr0.train", "--config", config, "--seed", str(seed),
           "--series", series, "--allow-dirty", "--no-mlflow"]
    sets = list(sets) + ([f"runtime.backend={backend}"] if backend else [])
    for item in sets:
        cmd += ["--set", item]
    if eval_test:
        cmd.append("--eval-test")
    t0 = time.perf_counter()
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    if out.returncode != 0:
        raise SystemExit(f"запуск упал: {' '.join(cmd)}\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
    meta = newest_run(series, seed)
    metrics = H.load_metrics(meta)
    return {"run_id": meta["run_id"], "seed": seed, "metrics": metrics,
            "wall_sec": round(dt, 2)}


def read_predictions(run_id):
    path = os.path.join(H.RUNS, run_id, "predictions.csv")
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)


# --------------------------------------------------------------------------
def cmd_seeds(args):
    series = "lr0_base_seeds"
    print("== эксперимент 1: повторяемость и разброс ==")
    a = run_train(args.config, series, 0, backend=args.backend)
    b = run_train(args.config, series, 0, backend=args.backend)
    pa, pb = read_predictions(a["run_id"]), read_predictions(b["run_id"])
    same_pred = bool(np.array_equal(pa, pb))
    same_hist = _same_history(a["run_id"], b["run_id"])

    seeds = []
    for seed in range(1, 6):
        res = run_train(args.config, series, seed, backend=args.backend)
        seeds.append({"seed": seed, "run_id": res["run_id"],
                      "val_acc": res["metrics"]["val_acc"],
                      "train_time_sec": res["metrics"]["train_time_sec"]})
        print(f"   seed={seed}: val_acc={res['metrics']['val_acc']:.4f}")

    # разбор ошибок на двух seed: где первый верно, второй — нет, и наоборот
    s1 = newest_run(series, seeds[0]["seed"])
    s2 = newest_run(series, seeds[1]["seed"])
    p1, p2 = read_predictions(s1["run_id"]), read_predictions(s2["run_id"])
    y_true = p1[:, 1]
    ok1, ok2 = p1[:, 2] == y_true, p2[:, 2] == y_true
    fixed = int(np.sum(~ok1 & ok2))
    broken = int(np.sum(ok1 & ~ok2))
    accs = np.array([s["val_acc"] for s in seeds])
    summary = {
        "experiment": "seeds",
        "config": args.config,
        "determinism": {"seed": 0, "same_history": same_hist, "same_predictions": same_pred,
                        "run_a": a["run_id"], "run_b": b["run_id"]},
        "seeds": seeds,
        "val_acc": {"min": float(accs.min()), "median": float(np.median(accs)),
                    "max": float(accs.max()),
                    "range_pp": float((accs.max() - accs.min()) * 100)},
        "train_time": {"min": float(min(s["train_time_sec"] for s in seeds)),
                       "median": float(np.median([s["train_time_sec"] for s in seeds])),
                       "max": float(max(s["train_time_sec"] for s in seeds))},
        "disagreement": {"seed_a": seeds[0]["seed"], "seed_b": seeds[1]["seed"],
                         "n": int(len(y_true)), "fixed": fixed, "broken": broken,
                         "fixed_1pp": fixed * 100.0 / len(y_true)},
        "paired_acc": {"seed_a": float(ok1.mean()), "seed_b": float(ok2.mean())},
    }
    H.write_json(os.path.join(REPORTS, "lr0_exp1.json"), summary)
    print(json.dumps({k: summary[k] for k in ("val_acc", "train_time", "disagreement")},
                     ensure_ascii=False, indent=1))
    return summary


def _same_history(run_a, run_b):
    """Сравниваем историю без колонки seconds: время в проверку повторяемости не входит."""
    def rows(run_id):
        p = os.path.join(H.RUNS, run_id, "history.csv")
        with open(p, encoding="utf-8") as f:
            lines = [ln.strip().split(",") for ln in f.readlines()[1:] if ln.strip()]
        return [ln[:4] for ln in lines]
    return rows(run_a) == rows(run_b)


# --------------------------------------------------------------------------
def _sample(rng):
    sets, params = [], {}
    for key, spec in SEARCH_SPACE.items():
        kind = spec[0]
        if kind == "log":
            v = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "logint":
            v = int(round(float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))))
        elif kind == "int":
            v = int(rng.integers(spec[1], spec[2] + 1))
        elif kind == "float":
            v = float(rng.uniform(spec[1], spec[2]))
        else:
            v = spec[1][int(rng.integers(0, len(spec[1])))]
        params[key] = v
        sets.append(f"{key}={v}")
    return sets, params


def cmd_search(args):
    print(f"== эксперимент 2: поиск гиперпараметров ({args.trials} попыток) ==")
    try:
        import optuna  # noqa: F401
        return _search_optuna(args)
    except ImportError:
        print("   Optuna не установлена — использую эквивалентный случайный поиск")
        return _search_random(args)


def _search_random(args):
    rng = np.random.default_rng(42)
    trials, t0 = [], time.perf_counter()
    for i in range(1, args.trials + 1):
        sets, params = _sample(rng)
        res = run_train(args.config, "lr0_search", 0, sets=sets, backend=args.backend)
        trials.append({"number": i, "params": params, "val_acc": res["metrics"]["val_acc"],
                       "state": "COMPLETE", "run_id": res["run_id"]})
        if i % 5 == 0 or i == 1:
            best = max(t["val_acc"] for t in trials)
            print(f"   trial {i:2d}: лучший val_acc={best:.4f}")
    return _finish_search(trials, time.perf_counter() - t0, "random", args)


def _search_optuna(args):
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler

    storage = "sqlite:///" + os.path.join(H.ROOT, "optuna.db")
    study = optuna.create_study(study_name="lr0_search", storage=storage, load_if_exists=True,
                                direction="maximize", sampler=TPESampler(seed=42),
                                pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5))

    def objective(trial):
        params = {
            "train.lr": trial.suggest_float("lr", 1e-4, 1e-1, log=True),
            "model.n_layers": trial.suggest_int("n_layers", 1, 3),
            "model.hidden": trial.suggest_int("hidden", 32, 512, log=True),
            "model.dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "train.weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "train.batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
        res = run_train(args.config, "lr0_search", 0,
                        sets=[f"{k}={v}" for k, v in params.items()], backend=args.backend)
        return res["metrics"]["val_acc"]

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=args.trials, n_jobs=1)
    trials = [{"number": t.number, "params": t.params, "val_acc": t.value or 0.0,
               "state": t.state.name} for t in study.trials]
    return _finish_search(trials, time.perf_counter() - t0, "optuna_tpe", args)


def _finish_search(trials, elapsed, sampler, args):
    best = max(trials, key=lambda t: t["val_acc"])
    os.makedirs(os.path.join(H.ROOT, "lr0", "configs"), exist_ok=True)
    cfg = cfgmod.load(os.path.join(H.ROOT, args.config))
    paths = {"lr": "train.lr", "n_layers": "model.n_layers", "hidden": "model.hidden",
             "dropout": "model.dropout", "weight_decay": "train.weight_decay",
             "batch_size": "train.batch_size"}
    for key, value in best["params"].items():
        cfgmod.set_by_path(cfg, paths.get(key, key), value)
    cfg["experiment"] = "lr0_best"
    best_path = os.path.join(H.ROOT, "lr0", "configs", "best.yaml")
    with open(best_path, "w", encoding="utf-8") as f:
        f.write(cfgmod.dumps(cfg) + "\n")
    summary = {
        "experiment": "search",
        "sampler": sampler,
        "n_trials": len(trials),
        "elapsed_sec": round(elapsed, 1),
        "best": {"number": best["number"], "val_acc": best["val_acc"], "params": best["params"]},
        "states": {s: sum(1 for t in trials if t["state"] == s)
                   for s in {t["state"] for t in trials}},
        "trials": trials,
        "best_config_path": os.path.relpath(best_path, H.ROOT),
    }
    H.write_json(os.path.join(REPORTS, "lr0_search.json"), summary)
    print(f"   лучшее значение val_acc={best['val_acc']:.4f} (trial {best['number']}), "
          f"конфигурация: {summary['best_config_path']}")
    return summary


# --------------------------------------------------------------------------
def cmd_final(args):
    print("== эксперимент 3: честное сравнение base и best (seed 101..105) ==")
    rows = []
    for seed in range(101, 106):
        base = run_train(args.config, "lr0_final_base", seed, eval_test=True, backend=args.backend)
        best = run_train(args.best, "lr0_final_best", seed, eval_test=True, backend=args.backend)
        d_val = best["metrics"]["val_acc"] - base["metrics"]["val_acc"]
        d_test = best["metrics"]["test_acc"] - base["metrics"]["test_acc"]
        rows.append({"seed": seed,
                     "base_val": base["metrics"]["val_acc"], "best_val": best["metrics"]["val_acc"],
                     "base_test": base["metrics"]["test_acc"], "best_test": best["metrics"]["test_acc"],
                     "d_val": d_val, "d_test": d_test,
                     "run_base": base["run_id"], "run_best": best["run_id"]})
        print(f"   seed={seed}: Δval={d_val * 100:+.2f} п.п., Δtest={d_test * 100:+.2f} п.п.")

    dv = np.array([r["d_val"] for r in rows])
    dt = np.array([r["d_test"] for r in rows])
    summary = {
        "experiment": "final",
        "base_config": args.config, "best_config": args.best,
        "rows": rows,
        "val": {"median": float(np.median(dv)), "min": float(dv.min()), "max": float(dv.max()),
                "all_positive": bool((dv > 0).all())},
        "test": {"median": float(np.median(dt)), "min": float(dt.min()), "max": float(dt.max()),
                 "all_positive": bool((dt > 0).all())},
        "mean_accuracy": {"base_val": float(np.mean([r["base_val"] for r in rows])),
                          "best_val": float(np.mean([r["best_val"] for r in rows])),
                          "base_test": float(np.mean([r["base_test"] for r in rows])),
                          "best_test": float(np.mean([r["best_test"] for r in rows]))},
    }
    H.write_json(os.path.join(REPORTS, "lr0_exp3.json"), summary)
    print(json.dumps({k: summary[k] for k in ("val", "test")}, ensure_ascii=False, indent=1))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="LR0: эксперименты")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("seeds"); s.add_argument("--config", default="lr0/configs/base.yaml")
    s.add_argument("--backend", default=None)
    q = sub.add_parser("search"); q.add_argument("--config", default="lr0/configs/base.yaml")
    q.add_argument("--trials", type=int, default=40); q.add_argument("--backend", default=None)
    f = sub.add_parser("final"); f.add_argument("--config", default="lr0/configs/base.yaml")
    f.add_argument("--best", default="lr0/configs/best.yaml"); f.add_argument("--backend", default=None)
    args = p.parse_args(argv)
    if not args.cmd:
        p.print_help()
        print("\nДоступные режимы: seeds | search --trials 40 | final")
        print("Например: python -m lr0.experiments seeds")
        return 0
    os.makedirs(REPORTS, exist_ok=True)
    if args.backend:
        os.environ["LR0_BACKEND"] = args.backend
    return {"seeds": cmd_seeds, "search": cmd_search, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
