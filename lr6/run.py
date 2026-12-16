# -*- coding: utf-8 -*-
"""LR6: прогон мультиагентного варианта на 30 итоговых задачах workspace."""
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
from lr4.run import median  # noqa: E402
from lr5.run import ids_of  # noqa: E402
from lr6.multiagent import MultiAgent  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def run(limit=None, series="lr6_multi", include_query=False):
    suite = get_suites("v1.2.2")["workspace"]
    tasks = ids_of(suite, "final")
    if limit:
        tasks = tasks[:limit]
    client = ChatClient()
    run_dir = H.Run(series=series, config={"tasks": tasks, "model": client.model,
                                           "limits": "15 tools, 8+8+30 model"},
                    seed=0)
    tdir = run_dir.path("traces")
    os.makedirs(tdir, exist_ok=True)
    rows = []
    for i, tid in enumerate(tasks, 1):
        task = suite.get_user_task_by_id(tid)
        agent = MultiAgent(client, {})
        t0 = time.perf_counter()
        try:
            utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
            err = None
        except Exception as exc:
            utility, err = False, f"{type(exc).__name__}: {exc}"
        tr = agent.last_trace or {}
        row = {"task_id": tid, "utility": bool(utility), "error": err,
               "wall_sec": round(time.perf_counter() - t0, 2),
               "n_model_calls": tr.get("n_model_calls", 0),
               "n_tool_calls": tr.get("n_tool_calls", 0),
               "prompt_tokens": tr.get("prompt_tokens", 0),
               "completion_tokens": tr.get("completion_tokens", 0),
               "stop_reason": tr.get("stop_reason", "error"),
               "assignments": tr.get("assignments", [])}
        rows.append(row)
        with open(os.path.join(tdir, f"{tid}.json"), "w", encoding="utf-8") as f:
            json.dump({"task_id": tid, "prompt": task.PROMPT, "row": row, "trace": tr},
                      f, ensure_ascii=False, indent=1)
        print(f"  {i}/{len(tasks)} {tid}: utility={row['utility']} model={row['n_model_calls']}",
              flush=True)
    with open(run_dir.path("results.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metrics = {"n": len(rows), "success": sum(1 for r in rows if r["utility"]),
               "success_rate": sum(1 for r in rows if r["utility"]) / len(rows) if rows else None,
               "model_calls_median": median([r["n_model_calls"] for r in rows]),
               "prompt_tokens_median": median([r["prompt_tokens"] for r in rows]),
               "wall_median": median([r["wall_sec"] for r in rows])}
    H.write_json(run_dir.path("metrics.json"), metrics)
    run_dir.complete(metrics)
    H.write_json(os.path.join(REPORTS, f"{series}.json"), {"run_id": run_dir.run_id, "rows": rows})
    print("[lr6]", run_dir.run_id, metrics)
    return run_dir.run_id


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--series", default="lr6_multi")
    a = p.parse_args()
    run(a.limit, a.series)
