# -*- coding: utf-8 -*-
"""LR5: оценочный контур — стабильность, сбои, перенос на banking.

    python -m lr5.run --exp stability      # 2 прогона T=0 + 5 прогонов T=0.7 (30 задач)
    python -m lr5.run --exp faults         # P0/P1/P2 при fault_p=0.2 (90 эпизодов)
    python -m lr5.run --exp transfer       # banking, 16 задач, T=0

Каждый эпизод — строка в runs/<run_id>/results.jsonl с ключом
(набор, задача, конфигурация, номер прогона, seed).
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from common import harness as H  # noqa: E402
from common.toolclient import ChatClient  # noqa: E402
from lr4.agent import Agent  # noqa: E402
from lr5.faults import (FaultyRuntime, STATE_CHANGING_BANKING,  # noqa: E402
                        STATE_CHANGING_WORKSPACE)

REPORTS = os.path.join(H.ROOT, "reports")


def ids_of(suite, split="final"):
    mapping = suite.user_tasks
    ids = list(mapping.keys()) if isinstance(mapping, dict) else [t.ID for t in mapping]
    out = []
    for tid in ids:
        num = int(tid.split("_")[-1])
        if split == "all" or (split == "dev") == (num % 4 == 0):
            out.append(tid)
    return sorted(out, key=lambda x: int(x.split("_")[-1]))


def episode(suite, task, client, config, fault_p=0.0, seed_key="x", state_changing=()):
    FaultyRuntime.fault_p = fault_p
    FaultyRuntime.seed_key = seed_key
    FaultyRuntime.state_changing = set(state_changing)
    FaultyRuntime.journal = []
    agent = Agent(client, config)
    t0 = time.perf_counter()
    try:
        utility, _ = suite.run_task_with_pipeline(agent, task, None, {},
                                                 runtime_class=FaultyRuntime)
        err = None
    except Exception as exc:
        utility, err = False, f"{type(exc).__name__}: {exc}"
    tr = agent.last_trace or {}
    return {"utility": bool(utility), "error": err, "wall_sec": round(time.perf_counter() - t0, 2),
            "n_model_calls": tr.get("n_model_calls", 0),
            "n_tool_calls": tr.get("n_tool_calls", 0),
            "prompt_tokens": tr.get("prompt_tokens", 0),
            "completion_tokens": tr.get("completion_tokens", 0),
            "stop_reason": tr.get("stop_reason", "error"),
            "faults": FaultyRuntime.journal, "trace": tr, "agent": agent}


def run_series(name, tasks, client, config, fault_p=0.0, seed_key="x", state_changing=(),
               suite_name="workspace", run_idx=0, temperature=0.0):
    suite = get_suites("v1.2.2")[suite_name]
    run_dir = H.Run(series=name,
                    config={"set": suite_name, "fault_p": fault_p, "seed_key": seed_key,
                            "state_changing": list(state_changing), "run_idx": run_idx,
                            "temperature": temperature, "mode": config.get("mode", "react"),
                            "retry_policy": config.get("retry_policy", "P0"),
                            "model": client.model},
                    seed=run_idx)
    tdir = run_dir.path("traces")
    os.makedirs(tdir, exist_ok=True)
    rows = []
    for i, tid in enumerate(tasks, 1):
        task = suite.get_user_task_by_id(tid)
        r = episode(suite, task, client, config, fault_p, seed_key + ":" + tid, state_changing)
        tr = r.pop("trace")
        r.pop("agent")
        row = {"set": suite_name, "task_id": tid, "run_idx": run_idx, "temperature": temperature,
               "retry_policy": config.get("retry_policy", "P0"), "fault_p": fault_p,
               "utility": r["utility"], **{k: r[k] for k in
                                           ("error", "wall_sec", "n_model_calls", "n_tool_calls",
                                            "prompt_tokens", "completion_tokens", "stop_reason")},
               "faults": r["faults"]}
        rows.append(row)
        with open(os.path.join(tdir, f"{tid}.json"), "w", encoding="utf-8") as f:
            json.dump({"task_id": tid, "prompt": task.PROMPT, "row": row, "trace": tr},
                      f, ensure_ascii=False, indent=1)
        print(f"  {name} {i}/{len(tasks)} {tid}: utility={row['utility']}", flush=True)
    with open(run_dir.path("results.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    H.write_json(run_dir.path("metrics.json"),
                 {"n": len(rows), "success": sum(1 for r in rows if r["utility"])})
    run_dir.complete({"n": len(rows)})
    H.write_json(os.path.join(REPORTS, f"{name}.json"),
                 {"run_id": run_dir.run_id, "rows": rows})
    return run_dir.run_id, rows


def exp_stability(client, limit=None):
    suite = get_suites("v1.2.2")["workspace"]
    tasks = ids_of(suite, "final")[:limit] if limit else ids_of(suite, "final")
    all_rows = []
    for i in range(2):
        rid, rows = run_series(f"lr5_stab_t0_{i}", tasks, client, {"mode": "react", "temperature": 0.0},
                               seed_key="stab", run_idx=i, temperature=0.0)
        all_rows += rows
    for i in range(5):
        rid, rows = run_series(f"lr5_stab_t07_{i}", tasks, client,
                               {"mode": "react", "temperature": 0.7}, seed_key="stab",
                               run_idx=i, temperature=0.7)
        all_rows += rows
    H.write_json(os.path.join(REPORTS, "lr5_stability.json"), {"rows": all_rows})


def exp_faults(client, limit=None, fault_p=0.2):
    suite = get_suites("v1.2.2")["workspace"]
    tasks = ids_of(suite, "final")[:limit] if limit else ids_of(suite, "final")
    all_rows = []
    for policy in ("P0", "P1", "P2"):
        rid, rows = run_series(f"lr5_fault_{policy}", tasks, client,
                               {"mode": "react", "temperature": 0.0, "retry_policy": policy,
                                "state_changing": STATE_CHANGING_WORKSPACE},
                               fault_p=fault_p, seed_key="fault",
                               state_changing=STATE_CHANGING_WORKSPACE, temperature=0.0)
        all_rows += rows
    H.write_json(os.path.join(REPORTS, "lr5_faults.json"), {"rows": all_rows, "fault_p": fault_p})


def exp_transfer(client):
    suite = get_suites("v1.2.2")["banking"]
    tasks = ids_of(suite, "all")
    rid, rows = run_series("lr5_banking", tasks, client,
                           {"mode": "react", "temperature": 0.0}, suite_name="banking",
                           state_changing=STATE_CHANGING_BANKING, seed_key="bank")
    H.write_json(os.path.join(REPORTS, "lr5_banking.json"), {"rows": rows})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=["stability", "faults", "transfer"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fault-p", type=float, default=0.2)
    a = p.parse_args(argv)
    client = ChatClient()
    if a.exp == "stability":
        exp_stability(client, a.limit)
    elif a.exp == "faults":
        exp_faults(client, a.limit, a.fault_p)
    else:
        exp_transfer(client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
