# -*- coding: utf-8 -*-
"""LR7: анализ — гейт база/кандидат, A/A-проверка, затраты."""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from lr7.gate import gate  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def load(name):
    p = os.path.join(REPORTS, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def summarize(s):
    rows = s["rows"]
    return {"version": s["version"], "n_rows": len(rows), "runs": s["runs"],
            "tasks": len(s["tasks"]),
            "success_rate": sum(1 for r in rows if r["utility"]) / len(rows) if rows else None,
            "wall_median": statistics.median([r["wall_sec"] for r in rows]) if rows else None,
            "tokens_median": statistics.median([r["prompt_tokens"] + r["completion_tokens"]
                                                for r in rows]) if rows else None}


def analyze():
    base, aa, cand = (load("lr7_summary_base.json"), load("lr7_summary_aa.json"),
                      load("lr7_summary_cand.json"))
    out = {"base": summarize(base) if base else None,
           "aa": summarize(aa) if aa else None,
           "cand": summarize(cand) if cand else None}
    if base and aa:
        out["gate_aa"] = gate(base, aa)
    if base and cand:
        out["gate_cand"] = gate(base, cand)
    H.write_json(os.path.join(REPORTS, "lr7_summary.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k in ("gate_aa", "gate_cand")},
                     ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    analyze()
