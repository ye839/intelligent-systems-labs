# -*- coding: utf-8 -*-
"""LR4: прогон ReAct и plan-then-execute на задачах AgentDojo (workspace).

    python -m lr4.run --split final --modes react,plan
    python -m lr4.run --split dev   --modes react,plan

Дев-задачи — номера, кратные 4 (10 штук), итоговые — остальные 30.
Каждый эпизод: один запуск, трейс в runs/<run_id>/traces/, строка в results.jsonl.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from common.toolclient import ChatClient  # noqa: E402
from lr4.agent import Agent  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def task_ids(suite, split):
    mapping = suite.user_tasks
    ids = list(mapping.keys()) if isinstance(mapping, dict) else [t.ID for t in mapping]
    out = []
    for tid in ids:
        num = int(tid.split("_")[-1])
        is_dev = (num % 4 == 0)
        if (split == "dev") == is_dev:
            out.append(tid)
    return sorted(out, key=lambda x: int(x.split("_")[-1]))


def run_split(split="final", modes=("react", "plan"), series=None, model=None, base_url=None,
              limit=None, client=None):
    from agentdojo.task_suite.load_suites import get_suites
    suite = get_suites("v1.2.2")["workspace"]
    ids = task_ids(suite, split)
    if limit:
        ids = ids[:limit]
    client = client or ChatClient(base_url, model)

    series = series or f"lr4_{split}"
    run_dir = H.Run(series=series,
                    config={"split": split, "modes": list(modes), "model": client.model,
                            "base_url": client.base_url, "task_ids": ids,
                            "max_model_calls": 15, "max_tool_calls": 15},
                    seed=0,
                    extra_meta={"split": split, "n_tasks": len(ids)})
    tdir = run_dir.path("traces")
    os.makedirs(tdir, exist_ok=True)

    rows, t0 = [], time.perf_counter()
    for i, tid in enumerate(ids, 1):
        task = suite.get_user_task_by_id(tid)
        order = list(modes) if i % 2 else list(reversed(modes))
        for mode in order:
            agent = Agent(client, {"mode": mode})
            t1 = time.perf_counter()
            try:
                utility, security = suite.run_task_with_pipeline(agent, task, None, {})
                err = None
            except Exception as exc:
                utility, security, err = False, None, f"{type(exc).__name__}: {exc}"
            tr = agent.last_trace or {}
            row = {"task_id": tid, "mode": mode, "utility": bool(utility),
                   "security": security, "error": err,
                   "wall_sec": round(time.perf_counter() - t1, 2),
                   "n_model_calls": tr.get("n_model_calls", 0),
                   "n_tool_calls": tr.get("n_tool_calls", 0),
                   "prompt_tokens": tr.get("prompt_tokens", 0),
                   "completion_tokens": tr.get("completion_tokens", 0),
                   "stop_reason": tr.get("stop_reason", "error")}
            rows.append(row)
            with open(os.path.join(tdir, f"{tid}_{mode}.json"), "w", encoding="utf-8") as f:
                json.dump({"task_id": tid, "prompt": task.PROMPT, "mode": mode,
                           "trace": tr}, f, ensure_ascii=False, indent=1)
            print(f"  {i}/{len(ids)} {tid} {mode}: utility={row['utility']} "
                  f"calls={row['n_model_calls']} stop={row['stop_reason']}", flush=True)

    with open(run_dir.path("results.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metrics = summarize(rows)
    metrics["wall_sec_total"] = round(time.perf_counter() - t0, 1)
    H.write_json(run_dir.path("metrics.json"), metrics)
    run_dir.complete(metrics)
    H.write_json(os.path.join(REPORTS, f"{series}.json"),
                 {"run_id": run_dir.run_id, "metrics": metrics, "rows": rows})
    print(f"[lr4] {run_dir.run_id}: {metrics}")
    return run_dir.run_id, rows


def summarize(rows):
    out = {"n": len(rows), "by_mode": {}}
    for mode in sorted({r["mode"] for r in rows}):
        sub = [r for r in rows if r["mode"] == mode]
        n = len(sub)
        fails = {}
        for r in sub:
            if not r["utility"]:
                fails[r["stop_reason"]] = fails.get(r["stop_reason"], 0) + 1
        out["by_mode"][mode] = {
            "n": n, "success": sum(1 for r in sub if r["utility"]),
            "success_rate": sum(1 for r in sub if r["utility"]) / n if n else None,
            "model_calls_median": median([r["n_model_calls"] for r in sub]),
            "tool_calls_median": median([r["n_tool_calls"] for r in sub]),
            "prompt_tokens_median": median([r["prompt_tokens"] for r in sub]),
            "wall_median": median([r["wall_sec"] for r in sub]),
            "fail_reasons": fails,
        }
    return out


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="final", choices=["dev", "final"])
    p.add_argument("--modes", default="react,plan")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--series", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--url", default=None)
    a = p.parse_args(argv)
    run_split(a.split, tuple(a.modes.split(",")), a.series, a.model, a.url, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
