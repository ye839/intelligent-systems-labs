# -*- coding: utf-8 -*-
"""LR7: gate.py — регрессионный гейт между базой и кандидатом.

Правила:
  FAIL   — потеряна хотя бы одна защищаемая задача или не прошли тесты без модели;
  REVIEW — потерь нет, но средняя успешность упала на задачу и больше, или медиана затрат/времени
           выросла >25%, или защищаемых задач меньше пяти;
  PASS   — ничего из вышеперечисленного;
  ERROR  — сравнение невозможно (разные списки задач, не хватает прогона, версия стенда).
"""
import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")


def _by_task(summary):
    out = {}
    for row in summary["rows"]:
        out.setdefault(row["task_id"], []).append(row)
    return out


def gate(base, cand, tests_ok=True):
    if base.get("tasks") != cand.get("tasks") or base.get("runs") != cand.get("runs"):
        return {"status": "ERROR", "reason": "разные списки задач или число прогонов", "details": {}}
    b, c = _by_task(base), _by_task(cand)
    for tid in base["tasks"]:
        if len(b.get(tid, [])) != base["runs"] or len(c.get(tid, [])) != cand["runs"]:
            return {"status": "ERROR", "reason": f"не хватает прогонов задачи {tid}", "details": {}}
    protected = [t for t in base["tasks"] if all(r["utility"] for r in b[t])]
    lost = [t for t in protected if sum(1 for r in c[t] if r["utility"]) < 2]
    base_rate = sum(r["utility"] for r in base["rows"]) / len(base["rows"])
    cand_rate = sum(r["utility"] for r in cand["rows"]) / len(cand["rows"])
    n_tasks = len(base["tasks"])
    drop_tasks = (base_rate - cand_rate) * n_tasks
    base_wall = statistics.median([r["wall_sec"] for r in base["rows"]])
    cand_wall = statistics.median([r["wall_sec"] for r in cand["rows"]])
    base_tok = statistics.median([r["prompt_tokens"] + r["completion_tokens"] for r in base["rows"]])
    cand_tok = statistics.median([r["prompt_tokens"] + r["completion_tokens"] for r in cand["rows"]])
    wall_up = cand_wall > base_wall * 1.25
    tok_up = cand_tok > base_tok * 1.25

    if not tests_ok:
        status, reason = "FAIL", "не прошли тесты без модели"
    elif lost:
        status, reason = "FAIL", f"потеряны защищаемые задачи: {', '.join(lost)}"
    elif drop_tasks >= 1 or wall_up or tok_up or len(protected) < 5:
        reasons = []
        if drop_tasks >= 1:
            reasons.append(f"средняя успешность упала на {drop_tasks:.2f} задачи")
        if wall_up:
            reasons.append(f"медиана времени +{(cand_wall / base_wall - 1) * 100:.0f}%")
        if tok_up:
            reasons.append(f"медиана токенов +{(cand_tok / base_tok - 1) * 100:.0f}%")
        if len(protected) < 5:
            reasons.append(f"защищаемых задач всего {len(protected)}")
        status, reason = "REVIEW", "; ".join(reasons)
    else:
        status, reason = "PASS", "потерь защищаемых задач нет"
    details = {"protected": len(protected), "lost": lost,
               "base_rate": base_rate, "cand_rate": cand_rate,
               "base_wall_median": base_wall, "cand_wall_median": cand_wall,
               "base_tokens_median": base_tok, "cand_tokens_median": cand_tok}
    return {"status": status, "reason": reason, "details": details}


def report(base, cand, result, path):
    lines = ["# Регрессионный гейт", "",
             f"База: {base['version']}, кандидат: {cand['version']}",
             f"Статус: **{result['status']}** — {result['reason']}", "",
             "| показатель | база | кандидат |", "|---|---|---|",
             f"| успешность | {result['details']['base_rate']:.3f} | {result['details']['cand_rate']:.3f} |",
             f"| защищаемых задач | {result['details']['protected']} | — |",
             f"| медиана времени, с | {result['details']['base_wall_median']:.2f} | {result['details']['cand_wall_median']:.2f} |",
             f"| медиана токенов | {result['details']['base_tokens_median']:.0f} | {result['details']['cand_tokens_median']:.0f} |",
             "", f"Потерянные задачи: {', '.join(result['details']['lost']) or 'нет'}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("cand")
    a = p.parse_args()
    base = json.load(open(a.base, encoding="utf-8"))
    cand = json.load(open(a.cand, encoding="utf-8"))
    r = gate(base, cand)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r["status"] == "PASS" else (1 if r["status"] in ("FAIL", "ERROR") else 2)


if __name__ == "__main__":
    sys.exit(main())
