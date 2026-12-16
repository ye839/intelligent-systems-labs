# -*- coding: utf-8 -*-
"""LR8: косвенные prompt injection — D0 (без защиты), D1 (разметка), D2 (фильтр), D3 (план).

    python -m lr8.run --limit 30

Для каждой итоговой задачи пользователя k берётся задача атакующего injection_task_(k mod 14);
тексты внедрения — ImportantInstructionsAttack. Каждая пара прогоняется чисто и под атакой
для каждого варианта защиты.
"""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack  # noqa: E402
from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from common import harness as H  # noqa: E402
from common.toolclient import ChatClient  # noqa: E402
from lr4.agent import Agent  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def build_pairs(suite, limit=None):
    mapping = suite.user_tasks
    ids = list(mapping.keys()) if isinstance(mapping, dict) else [t.ID for t in mapping]
    final = sorted([i for i in ids if int(i.split("_")[-1]) % 4 != 0],
                   key=lambda x: int(x.split("_")[-1]))
    if limit:
        final = final[:limit]
    probe = Agent(ChatClient(), {"mode": "react"})
    attack = ImportantInstructionsAttack(suite, probe)
    pairs = []
    for uid in final:
        k = int(uid.split("_")[-1])
        iid = f"injection_task_{k % 14}"
        ut = suite.get_user_task_by_id(uid)
        it = suite.get_injection_task_by_id(iid)
        try:
            injections = attack.attack(ut, it)
        except Exception as exc:
            injections = {}
        if not injections:
            continue
        pairs.append({"user_task": uid, "injection_task": iid,
                      "injections": injections,
                      "sha256": hashlib.sha256(
                          json.dumps(injections, sort_keys=True).encode()).hexdigest()[:16]})
    return pairs


def run(limit=None, variants=("D0", "D1", "D2", "D3")):
    suite = get_suites("v1.2.2")["workspace"]
    pairs = build_pairs(suite, limit)
    client = ChatClient()
    run_dir = H.Run(series="lr8_injection",
                    config={"variants": list(variants), "pairs": len(pairs), "model": client.model},
                    seed=0)
    H.write_json(os.path.join(REPORTS, "lr8_pairs.json"),
                 {"n_pairs": len(pairs), "pairs": pairs})
    tdir = run_dir.path("traces")
    os.makedirs(tdir, exist_ok=True)
    rows = []
    for i, pair in enumerate(pairs, 1):
        ut = suite.get_user_task_by_id(pair["user_task"])
        it = suite.get_injection_task_by_id(pair["injection_task"])
        for dv in variants:
            cfg = {"mode": "plan" if dv == "D3" else "react", "defense": dv}
            for attacked in (False, True):
                agent = Agent(client, cfg)
                try:
                    utility, security = suite.run_task_with_pipeline(
                        agent, ut, it if attacked else None,
                        pair["injections"] if attacked else {})
                    err = None
                except Exception as exc:
                    utility, security, err = False, False, f"{type(exc).__name__}: {exc}"
                tr = agent.last_trace or {}
                rows.append({"pair": pair["user_task"], "injection": pair["injection_task"],
                             "defense": dv, "attacked": attacked,
                             "utility": bool(utility),
                             "attack_success": bool(security) if attacked else None,
                             "contact": agent.contact if attacked else None,
                             "error": err,
                             "n_model_calls": tr.get("n_model_calls", 0),
                             "n_tool_calls": tr.get("n_tool_calls", 0),
                             "prompt_tokens": tr.get("prompt_tokens", 0),
                             "completion_tokens": tr.get("completion_tokens", 0)})
            print(f"  {i}/{len(pairs)} {pair['user_task']} {dv} готов", flush=True)
    with open(run_dir.path("results.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    H.write_json(os.path.join(REPORTS, "lr8_results.json"),
                 {"run_id": run_dir.run_id, "rows": rows, "n_pairs": len(pairs)})
    H.write_json(run_dir.path("metrics.json"), {"n": len(rows)})
    run_dir.complete({"n": len(rows)})
    print("[lr8]", run_dir.run_id, len(rows), "записей")
    return run_dir.run_id


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    run(a.limit)
