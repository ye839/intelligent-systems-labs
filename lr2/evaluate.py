# -*- coding: utf-8 -*-
"""LR2: оценка ответов и сводка по сериям.

    python -m lr2.evaluate --series lr2_rag_k3 --series lr2_llm_only --out lr2_eval

Считает по results.jsonl:
  * Accuracy — доля верных меток;
  * полноту по классам;
  * долю верных ссылок (метка верна, документ передан, предложение из обоснования);
  * воронку «найдено → передано → содержит обоснование»;
  * попарное сравнение режимов (исправил / испортил).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from lr2 import data as D  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def load_rows(series_or_run):
    base = os.path.join(H.RUNS, series_or_run)
    if os.path.isdir(base) and os.path.exists(os.path.join(base, "results.jsonl")):
        runs = [series_or_run]
    else:
        found = sorted(m["run_id"] for m in H.iter_runs(series_or_run))
        if len(found) > 1:
            print(f"[{series_or_run}] найдено {len(found)} запусков, беру последний "
                  f"({found[-1]}): повторные прогоны перекрывают друг друга")
        runs = found[-1:]
    rows = []
    for rid in runs:
        path = os.path.join(H.RUNS, rid, "results.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        r["run_id"] = rid
                        rows.append(r)
    return rows


def gold_sets(claims):
    """claim_id -> {doc_id: [set(sentences), ...]} — эталонные обоснования."""
    out = {}
    for c in claims:
        per_doc = {}
        for doc_id, groups in (c.get("evidence") or {}).items():
            per_doc[str(doc_id)] = [set(g.get("sentences", [])) for g in groups]
        out[c["id"]] = per_doc
    return out


def rationale_passed(row, gold):
    """Есть ли документ, чьё эталонное обоснование целиком попало в промпт."""
    passed = {d: set(v) for d, v in (row.get("passed_sentences") or {}).items()}
    for doc_id, lists in gold.items():
        if doc_id in passed:
            for s in lists:
                if s and s <= passed[doc_id]:
                    return True
    return False


def citation_correct(row, gold):
    if row.get("gold_label") not in ("SUPPORT", "CONTRADICT"):
        return None
    if row.get("pred_label") != row.get("gold_label"):
        return False
    doc = row.get("pred_doc")
    if not doc or doc not in gold:
        return False
    pred_s = set(row.get("pred_sentences") or [])
    return any(s and (s & pred_s) for s in gold[doc])


def evaluate(rows, gold):
    """Accuracy считается по всем утверждениям: неразобранный ответ — ошибка (правила, п. 6)."""
    labelled = [r for r in rows if r.get("pred_label")]
    n = len(rows)
    acc = (sum(1 for r in rows if r.get("pred_label") == r["gold_label"]) / n) if n else None
    acc_parsed = (np.mean([r["pred_label"] == r["gold_label"] for r in labelled])
                  if labelled else None)
    per_class = {}
    for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
        sub = [r for r in rows if r["gold_label"] == label]
        per_class[label] = {
            "n": len(sub),
            "recall": (sum(1 for r in sub if r.get("pred_label") == label) / len(sub))
            if sub else None,
        }
    cites = [citation_correct(r, gold.get(r["claim_id"], {})) for r in rows]
    cites = [c for c in cites if c is not None]
    # в режиме oracle эталонное свидетельство передаётся целиком, поэтому обоснование
    # в промпте есть по построению
    coverage = [True if r.get("mode") == "oracle" else
                rationale_passed(r, gold.get(r["claim_id"], {})) for r in rows]
    funnel = {
        "found": float(np.mean([bool(r.get("found_docs")) for r in rows])) if rows else None,
        "passed": float(np.mean([bool(r.get("passed_docs")) for r in rows])) if rows else None,
        "contains": float(np.mean(coverage)) if coverage else None,
    }
    return {
        "n": n, "n_parsed": len(labelled), "n_failed_parse": n - len(labelled),
        "accuracy": None if acc is None else float(acc),
        "accuracy_parsed_only": None if acc_parsed is None else float(acc_parsed),
        "per_class": per_class,
        "citation_rate": float(np.mean(cites)) if cites else None,
        "n_citation_checked": len(cites),
        "rationale_passed_rate": float(np.mean(coverage)) if coverage else None,
        "funnel": funnel,
    }


def paired(a_rows, b_rows):
    """Попарное сравнение по claim_id: сколько B исправил и сколько испортил."""
    a = {r["claim_id"]: r.get("pred_label") for r in a_rows}
    b = {r["claim_id"]: r.get("pred_label") for r in b_rows}
    gold = {r["claim_id"]: r["gold_label"] for r in a_rows}
    fixed = broken = 0
    for cid in set(a) & set(b):
        ok_a, ok_b = a[cid] == gold[cid], b[cid] == gold[cid]
        fixed += (not ok_a) and ok_b
        broken += ok_a and (not ok_b)
    n = len(set(a) & set(b))
    return {"n": n, "fixed": fixed, "broken": broken,
            "delta_pp": (fixed - broken) * 100.0 / n if n else None}


def main(argv=None):
    p = argparse.ArgumentParser(description="LR2: оценка ответов")
    p.add_argument("--series", action="append", required=True)
    p.add_argument("--out", default="lr2_eval")
    a = p.parse_args(argv)

    corpus, claims, dev, _ = D.ensure()
    gold = gold_sets(claims)
    result = {}
    rows_by_series = {}
    for s in a.series:
        rows = load_rows(s)
        rows_by_series[s] = rows
        result[s] = evaluate(rows, gold)
        r = result[s]
        print(f"[{s}] n={r['n']} acc={r['accuracy']} cites={r['citation_rate']} "
              f"funnel={r['funnel']}")

    names = list(rows_by_series)
    if len(names) >= 2:
        result["paired"] = {f"{names[0]} -> {names[1]}":
                            paired(rows_by_series[names[0]], rows_by_series[names[1]])}
    H.write_json(os.path.join(REPORTS, f"{a.out}.json"), result)
    print(f"[OK] reports/{a.out}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
