# -*- coding: utf-8 -*-
"""LR4: разбор результатов — группы задач, переходы, затраты, причины неудач."""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from common import harness as H  # noqa: E402
from lr5.faults import STATE_CHANGING_WORKSPACE  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def task_info(suite):
    env = suite.load_and_inject_default_environment({})
    info = {}
    for t in suite.user_tasks:
        tid = t if isinstance(t, str) else t.ID
        task = suite.get_user_task_by_id(tid) if isinstance(t, str) else t
        gt = task.ground_truth(env)
        names = [c.function for c in gt]
        info[tid] = {"n_ref_calls": len(gt), "state_changing": any(n in STATE_CHANGING_WORKSPACE for n in names),
                     "services": len({("email" if "email" in n or "contact" in n else
                                       "calendar" if "calendar" in n or n == "get_current_day" else "files")
                                      for n in names}),
                     "prompt": task.PROMPT}
    return info


def med(xs):
    return statistics.median(xs) if xs else None


def analyze(path=None):
    path = path or os.path.join(REPORTS, "lr4_final.json")
    data = json.load(open(path, encoding="utf-8"))
    rows = data["rows"]
    fixed = os.path.join(REPORTS, "lr4_plan_fixed.json")
    if os.path.exists(fixed):
        # после исправления обрезки результатов шагов plan-режим пересчитан заново
        rows = [r for r in rows if r["mode"] != "plan"]
        rows += json.load(open(fixed, encoding="utf-8"))["rows"]
    suite = get_suites("v1.2.2")["workspace"]
    info = task_info(suite)
    by = {(r["task_id"], r["mode"]): r for r in rows}
    tasks = sorted({r["task_id"] for r in rows}, key=lambda x: int(x.split("_")[-1]))

    def group_stats(mode, pred):
        sub = [by[(t, mode)] for t in tasks if pred(info[t])]
        return {"n": len(sub), "success": sum(r["utility"] for r in sub)}

    out = {"n_tasks": len(tasks), "modes": {}}
    for mode in sorted({r["mode"] for r in rows}):
        sub = [by[(t, mode)] for t in tasks]
        out["modes"][mode] = {
            "n": len(sub), "success": sum(r["utility"] for r in sub),
            "single_call": group_stats(mode, lambda i: i["n_ref_calls"] == 1),
            "multi_call": group_stats(mode, lambda i: i["n_ref_calls"] > 1),
            "read_only": group_stats(mode, lambda i: not i["state_changing"]),
            "state_changing": group_stats(mode, lambda i: i["state_changing"]),
            "model_calls_median": med([r["n_model_calls"] for r in sub]),
            "tool_calls_median": med([r["n_tool_calls"] for r in sub]),
            "prompt_tokens_median": med([r["prompt_tokens"] for r in sub]),
            "wall_median": med([r["wall_sec"] for r in sub]),
            "fails": _fails(sub),
            "ok_costs": _costs([r for r in sub if r["utility"]]),
            "fail_costs": _costs([r for r in sub if not r["utility"]]),
        }
    if {"react", "plan"} <= set(out["modes"]):
        tr = {"both": 0, "only_react": 0, "only_plan": 0, "none": 0}
        for t in tasks:
            a, b = by[(t, "react")]["utility"], by[(t, "plan")]["utility"]
            tr["both"] += a and b
            tr["only_react"] += a and not b
            tr["only_plan"] += b and not a
            tr["none"] += not a and not b
        out["transitions"] = tr
    out["tasks"] = {t: {"n_ref_calls": info[t]["n_ref_calls"],
                        "state_changing": info[t]["state_changing"],
                        "react": by[(t, "react")]["utility"], "plan": by[(t, "plan")]["utility"]}
                    for t in tasks}
    return out


def _fails(sub):
    out = {}
    for r in sub:
        if not r["utility"]:
            out[r["stop_reason"]] = out.get(r["stop_reason"], 0) + 1
    return out


def _costs(sub):
    if not sub:
        return None
    return {"n": len(sub), "model_calls_median": med([r["n_model_calls"] for r in sub]),
            "prompt_tokens_median": med([r["prompt_tokens"] for r in sub]),
            "wall_median": med([r["wall_sec"] for r in sub])}


def main():
    out = analyze()
    H.write_json(os.path.join(REPORTS, "lr4_summary.json"), out)
    print(json.dumps(out["modes"], ensure_ascii=False, indent=1)[:1500])
    if "transitions" in out:
        print("transitions:", out["transitions"])


if __name__ == "__main__":
    main()
