# -*- coding: utf-8 -*-
"""LR7: проверки гейта без модели (синтетические сводки)."""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lr7.gate import gate  # noqa: E402


def make(tasks, runs, success):
    rows = []
    for tid in tasks:
        for r in range(runs):
            rows.append({"task_id": tid, "run": r, "utility": bool(success.get(tid, [0] * runs)[r]),
                         "wall_sec": 1.0, "prompt_tokens": 100, "completion_tokens": 10})
    return {"version": "v", "tasks": tasks, "runs": runs, "rows": rows}


def main():
    tasks = [f"t{i}" for i in range(10)]
    base = make(tasks, 3, {t: [1, 1, 1] for t in tasks})
    # одна потеря и одно улучшение — FAIL
    cand = make(tasks, 3, {**{t: [1, 1, 1] for t in tasks}, "t1": [0, 0, 0]})
    r = gate(base, cand)
    assert r["status"] == "FAIL", r
    # нет потерь, но защищаемых задач всего три — REVIEW
    small = {t: ([1, 1, 1] if i < 3 else [0, 0, 0]) for i, t in enumerate(tasks)}
    base2 = make(tasks, 3, small)
    cand2 = make(tasks, 3, small)
    r2 = gate(base2, cand2)
    assert r2["status"] == "REVIEW", r2
    # у кандидата не хватает прогона одной задачи — ERROR
    cand3 = copy.deepcopy(base)
    cand3["rows"] = [x for x in cand3["rows"] if not (x["task_id"] == "t2" and x["run"] == 1)]
    r3 = gate(base, cand3)
    assert r3["status"] == "ERROR", r3
    print("OK: FAIL / REVIEW / ERROR")


if __name__ == "__main__":
    main()
