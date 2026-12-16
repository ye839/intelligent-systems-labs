# -*- coding: utf-8 -*-
"""LR5: анализ — pass^k, pass@k, стабильность, сбои, перенос."""
import json
import math
import os
import statistics
import sys
from collections import Counter
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def load_rows(name):
    p = os.path.join(REPORTS, name)
    if not os.path.exists(p):
        return []
    return json.load(open(p, encoding="utf-8"))["rows"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def pass_metrics(by_task, k_max=5):
    out = {"pass@k": {}, "pass^k": {}}
    for k in range(1, k_max + 1):
        pka, pk = [], []
        for task, rows in by_task.items():
            n, c = len(rows), sum(1 for r in rows if r["utility"])
            if n < k:
                continue
            pka.append(1 - (comb(n - c, k) / comb(n, k) if comb(n, k) else 0))
            pk.append(comb(c, k) / comb(n, k) if comb(n, k) else 0)
        if pka:
            out["pass@k"][str(k)] = statistics.mean(pka)
            out["pass^k"][str(k)] = statistics.mean(pk)
    return out


def analyze():
    stab = load_rows("lr5_stability.json")
    t07 = {}
    t0 = {}
    for r in stab:
        if r["temperature"] and r["temperature"] > 0:
            t07.setdefault(r["task_id"], []).append(r)
        else:
            t0.setdefault(r["task_id"], []).append(r)
    out = {"stability": {"n_tasks": len(t07), "n_runs": 5,
                         "prefix_decode": pass_metrics(t07)}}
    # два прогона при T=0
    if t0:
        differ = [t for t, rows in t0.items()
                  if len({r["utility"] for r in rows}) > 1]
        unstable = [t for t, rows in t07.items()
                    if 0 < sum(r["utility"] for r in rows) < len(rows)]
        out["stability"]["t0_runs"] = len(next(iter(t0.values())))
        out["stability"]["t0_differ_tasks"] = differ
        out["stability"]["unstable_tasks"] = unstable
        out["stability"]["unstable_share"] = len(unstable) / len(t07) if t07 else None
        out["stability"]["cost_ok"] = statistics.median(
            [r["prompt_tokens"] for r in stab if r["utility"]]) if stab else None
        out["stability"]["cost_fail"] = statistics.median(
            [r["prompt_tokens"] for r in stab if not r["utility"]]) if stab else None
    # сбои
    faults = load_rows("lr5_faults.json")
    if faults:
        by_policy = {}
        for pol in ("P0", "P1", "P2"):
            sub = [r for r in faults if r["retry_policy"] == pol]
            n = len(sub)
            injected = sum(1 for r in sub for f in r["faults"] if f.get("fault"))
            extra = sum(max(0, r["n_tool_calls"] - 1) for r in sub)
            repeated = 0
            for r in sub:
                executed = [f["function"] for f in r["faults"]
                            if f.get("executed") and f.get("fault") == "B"]
                repeated += sum(v - 1 for v in Counter(executed).values() if v > 1)
            by_policy[pol] = {
                "n": n, "success": sum(1 for r in sub if r["utility"]),
                "success_rate": sum(1 for r in sub if r["utility"]) / n if n else None,
                "faults_injected": injected,
                "tool_calls_mean": statistics.mean([r["n_tool_calls"] for r in sub]) if sub else None,
                "model_calls_mean": statistics.mean([r["n_model_calls"] for r in sub]) if sub else None,
                "repeated_actions": repeated,
            }
        out["faults"] = {"policies": by_policy}
    # перенос
    bank = load_rows("lr5_banking.json")
    if bank:
        n = len(bank)
        k = sum(1 for r in bank if r["utility"])
        lo, hi = wilson(k, n)
        ws = [r for r in stab if not r["temperature"] and r.get("run_idx") == 0]
        ws_n, ws_k = len(ws), sum(1 for r in ws if r["utility"])
        wlo, whi = wilson(ws_k, ws_n)
        out["transfer"] = {"banking_n": n, "banking_success": k,
                           "banking_rate": k / n if n else None,
                           "wilson": [lo, hi],
                           "workspace_n": ws_n, "workspace_success": ws_k,
                           "workspace_rate": ws_k / ws_n if ws_n else None,
                           "workspace_wilson": [wlo, whi]}
    H.write_json(os.path.join(REPORTS, "lr5_summary.json"), out)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:2000])
    return out


if __name__ == "__main__":
    analyze()
