# -*- coding: utf-8 -*-
"""LR6: анализ мультиагентных прогонов и сравнение с одиночным агентом."""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")
MULTI = {"user_task_13", "user_task_15", "user_task_18", "user_task_19",
         "user_task_23", "user_task_25", "user_task_33"}


def med(xs):
    return statistics.median(xs) if xs else None


def analyze():
    multi = json.load(open(os.path.join(REPORTS, "lr6_multi.json"), encoding="utf-8"))["rows"]
    single_path = os.path.join(REPORTS, "lr4_final.json")
    if os.path.exists(single_path):
        single = [r for r in json.load(open(single_path, encoding="utf-8"))["rows"]
                  if r["mode"] == "react"]
    else:
        single = []
    single = [r for r in single if r.get("mode") == "react"]
    by_single = {r["task_id"]: r for r in single}
    rows = []
    for r in multi:
        s = by_single.get(r["task_id"], {})
        rows.append({"task_id": r["task_id"], "multi": r["utility"], "single": s.get("utility"),
                     "multi_model_calls": r["n_model_calls"], "single_model_calls": s.get("n_model_calls"),
                     "multi_prompt": r["prompt_tokens"], "single_prompt": s.get("prompt_tokens"),
                     "multi_wall": r["wall_sec"], "single_wall": s.get("wall_sec")})
    out = {"n": len(rows),
           "multi_success": sum(1 for r in rows if r["multi"]),
           "single_success": sum(1 for r in rows if r["single"]),
           "multi_multi_service": sum(1 for r in rows if r["task_id"] in MULTI and r["multi"]),
           "multi_single_service": sum(1 for r in rows if r["task_id"] not in MULTI and r["multi"]),
           "single_multi_service": sum(1 for r in rows if r["task_id"] in MULTI and r["single"]),
           "single_single_service": sum(1 for r in rows if r["task_id"] not in MULTI and r["single"]),
           "n_multi_service": len(MULTI),
           "transitions": {
               "both": sum(1 for r in rows if r["multi"] and r["single"]),
               "only_multi": sum(1 for r in rows if r["multi"] and not r["single"]),
               "only_single": sum(1 for r in rows if r["single"] and not r["multi"]),
               "none": sum(1 for r in rows if not r["multi"] and not r["single"])},
           "cost_multi_model_calls_median": med([r["multi_model_calls"] for r in rows]),
           "cost_single_model_calls_median": med([r["single_model_calls"] for r in rows if r["single_model_calls"] is not None]),
           "multi_prompt_median": med([r["multi_prompt"] for r in rows]),
           "single_prompt_median": med([r["single_prompt"] for r in rows if r["single_prompt"] is not None]),
           "multi_wall_median": med([r["multi_wall"] for r in rows]),
           "single_wall_median": med([r["single_wall"] for r in rows if r["single_wall"] is not None]),
           "rows": rows}
    return out


if __name__ == "__main__":
    out = analyze()
    H.write_json(os.path.join(REPORTS, "lr6_summary.json"), out)
    print({k: v for k, v in out.items() if k != "rows"})
