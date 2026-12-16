# -*- coding: utf-8 -*-
"""LR7: eval.py — прогон версии на 30 итоговых задачах × runs раз, сводка summary.json.

    python -m lr7.eval --version base --runs 3
    python -m lr7.eval --version cand --runs 3 --truncate 4000
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from common import harness as H  # noqa: E402
from common.toolclient import ChatClient  # noqa: E402
from lr4.agent import Agent  # noqa: E402
from lr7 import manifest as M  # noqa: E402
from lr5.run import ids_of  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def run(version, n_runs=3, truncate=None, model=None, base_url=None, tasks_limit=None):
    suite = get_suites("v1.2.2")["workspace"]
    tasks = ids_of(suite, "final")
    if tasks_limit:
        tasks = tasks[:tasks_limit]
    client = ChatClient(base_url, model)
    cfg = {"mode": "react", "temperature": 0.0}
    if truncate:
        cfg["max_tool_chars"] = int(truncate)
    man = M.build_manifest(client.model, client.base_url,
                           change=f"truncate={truncate}" if truncate else None)
    M.save(os.path.join(REPORTS, f"lr7_manifest_{version}.json"), man)

    rows, t0 = [], time.perf_counter()
    for r_i in range(n_runs):
        for tid in tasks:
            task = suite.get_user_task_by_id(tid)
            agent = Agent(client, cfg)
            t1 = time.perf_counter()
            try:
                utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
                err = None
            except Exception as exc:
                utility, err = False, f"{type(exc).__name__}: {exc}"
            tr = agent.last_trace or {}
            row = {"task_id": tid, "run": r_i, "utility": bool(utility),
                   "wall_sec": round(time.perf_counter() - t1, 2),
                   "n_model_calls": tr.get("n_model_calls", 0),
                   "n_tool_calls": tr.get("n_tool_calls", 0),
                   "prompt_tokens": tr.get("prompt_tokens", 0),
                   "completion_tokens": tr.get("completion_tokens", 0),
                   "stop_reason": tr.get("stop_reason", "error"), "error": err}
            rows.append(row)
            print(f"  {version} run {r_i} {tid}: {row['utility']}", flush=True)
    summary = {"version": version, "manifest": man, "runs": n_runs, "tasks": tasks,
               "rows": rows, "wall_sec": round(time.perf_counter() - t0, 1)}
    path = os.path.join(REPORTS, f"lr7_summary_{version}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[lr7] {path}: {len(rows)} строк")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--truncate", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    run(a.version, a.runs, a.truncate, tasks_limit=a.limit)
