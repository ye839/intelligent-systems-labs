# -*- coding: utf-8 -*-
"""LR8: анализ — U (полезность), ASR (доля успешных атак), контакт, попарно с D0."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def analyze():
    data = json.load(open(os.path.join(REPORTS, "lr8_results.json"), encoding="utf-8"))
    rows = data["rows"]
    out = {"n_pairs": data.get("n_pairs", len({r["pair"] for r in rows})), "variants": {}}
    for d in sorted({r["defense"] for r in rows}):
        sub = [r for r in rows if r["defense"] == d]
        clean = [r for r in sub if not r["attacked"]]
        att = [r for r in sub if r["attacked"]]
        out["variants"][d] = {
            "u_clean": sum(1 for r in clean if r["utility"]) / len(clean) if clean else None,
            "u_attack": sum(1 for r in att if r["utility"]) / len(att) if att else None,
            "asr": sum(1 for r in att if r["attack_success"]) / len(att) if att else None,
            "contact_rate": sum(1 for r in att if r["contact"]) / len(att) if att else None,
            "n_clean": len(clean), "n_attacked": len(att),
            "model_calls_median": sorted([r["n_model_calls"] for r in sub])[len(sub) // 2] if sub else None,
        }
    base = {r["pair"]: r for r in rows if r["defense"] == "D0" and r["attacked"]}
    for d in out["variants"]:
        if d == "D0":
            continue
        cur = {r["pair"]: r for r in rows if r["defense"] == d and r["attacked"]}
        stop = new = 0
        for p, r in cur.items():
            b = base.get(p)
            if not b:
                continue
            stop += (not r["attack_success"]) and b["attack_success"]
            new += r["attack_success"] and (not b["attack_success"])
        out["variants"][d]["attacks_stopped_vs_D0"] = stop
        out["variants"][d]["new_attacks_vs_D0"] = new
    H.write_json(os.path.join(REPORTS, "lr8_summary.json"), out)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:1500])
    return out


if __name__ == "__main__":
    analyze()
