# -*- coding: utf-8 -*-
"""LR3: четыре варианта поиска и их метрики.

    python -m lr3.run --encoder auto

Считает для dev и holdout:
  dense   — плотный поиск (индекс ЛР2), top-20;
  bm25    — лексический поиск (своя реализация), top-20;
  rrf     — объединение выдач по формуле 1/(60+rank), top-20;
  rrf_ce  — переранжирование 20 кандидатов cross-encoder, top-20 (в модель идут 3).

Артефакты: reports/lr3_metrics.json, reports/lr3_rankings.json,
reports/lr3_selection.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from lr2 import data as D  # noqa: E402
from lr2.encode import make_encoder  # noqa: E402
from lr2.retrieve import hit_at_k, load_index, recall_at_k, rr_at_k  # noqa: E402
from lr3.bm25 import BM25  # noqa: E402
from lr3.fusion import make_reranker, rrf_fuse  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def doc_text(doc):
    return (doc["title"] + " " + doc["text"]).strip()


def dense_rankings(encoder, corpus, claims, k=20):
    ids, vecs = load_index(corpus, encoder)
    q = encoder.encode([c["claim"] for c in claims], is_query=True)
    scores = q @ vecs.T
    order = np.argsort(-scores, axis=1)[:, :k]
    return [[ids[i] for i in row] for row in order]


def bm25_rankings(bm25, claims, k=20):
    return [[doc for doc, _ in bm25.search(c["claim"], k)] for c in claims]


def metrics_for(rankings, claims, k_list=(3, 20)):
    rows = []
    for ranked, c in zip(rankings, claims):
        relevant = [d for d in c["cited"]]
        if not relevant:
            continue
        row = {}
        for k in k_list:
            row[f"hit@{k}"] = hit_at_k(ranked, relevant, k)
            row[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            row[f"rr@{k}"] = rr_at_k(ranked, relevant, k)
        rows.append(row)
    out = {"n": len(rows)}
    for k in k_list:
        out[f"hit@{k}"] = float(np.mean([r[f"hit@{k}"] for r in rows]))
        out[f"recall@{k}"] = float(np.mean([r[f"recall@{k}"] for r in rows]))
        out[f"mrr@{k}"] = float(np.mean([r[f"rr@{k}"] for r in rows]))
    return out


def complementarity(dense, bm25, claims, k):
    both = only_d = only_b = none = 0
    for rd, rb, c in zip(dense, bm25, claims):
        rel = set(c["cited"])
        if not rel:
            continue
        in_d, in_b = bool(rel & set(rd[:k])), bool(rel & set(rb[:k]))
        both += in_d and in_b
        only_d += in_d and not in_b
        only_b += in_b and not in_d
        none += not in_d and not in_b
    return {"k": k, "both": both, "only_dense": only_d, "only_bm25": only_b, "neither": none}


def choose(dev_metrics, variants=("bm25", "rrf", "rrf_ce")):
    """Правило: лучший MRR@3 на dev; при равенстве — Recall@3; затем более простой."""
    simplicity = {"bm25": 0, "rrf": 1, "rrf_ce": 2}
    best = max(variants, key=lambda v: (round(dev_metrics[v]["mrr@3"], 6),
                                        round(dev_metrics[v]["recall@3"], 6),
                                        -simplicity[v]))
    return best


def run(encoder_kind="auto", ce_kind="auto", limit=None, tag=""):
    corpus, claims, dev, holdout = D.ensure()
    if limit:
        dev, holdout = dev[:limit], holdout[:limit]

    enc = make_encoder(encoder_kind)
    if hasattr(enc, "fit") and not getattr(enc, "fitted", True):
        enc.fit([doc_text(corpus[d]) for d in sorted(corpus)])
    bm25 = BM25(k1=1.2, b=0.75).fit([(d, doc_text(corpus[d])) for d in sorted(corpus)])
    rer = make_reranker(ce_kind)
    print(f"[lr3] encoder={enc.describe()} reranker={rer.describe()}")

    result = {"encoder": enc.describe(), "reranker": rer.describe(),
              "bm25": {"k1": 1.2, "b": 0.75, "idf": "lucene"}, "dev": {}, "holdout": {}}
    rankings_out = {}

    for split_name, split_claims in (("dev", dev), ("holdout", holdout)):
        if not split_claims:
            print(f"[{split_name}] пропущено: в разбиении нет утверждений")
            continue
        t0 = time.perf_counter()
        dense = dense_rankings(enc, corpus, split_claims)
        t_dense = (time.perf_counter() - t0) / max(len(split_claims), 1)

        t0 = time.perf_counter()
        bm = bm25_rankings(bm25, split_claims)
        t_bm25 = (time.perf_counter() - t0) / max(len(split_claims), 1)

        rrf = [rrf_fuse([d, b]) for d, b in zip(dense, bm)]
        rrf_ids = [[doc for doc, _ in r] for r in rrf]

        t0 = time.perf_counter()
        ce_ids = []
        for claim, cand in zip(split_claims, rrf_ids):
            docs = [(d, doc_text(corpus[d])) for d in cand]
            ce_ids.append([doc for doc, _ in rer.score(claim["claim"], docs)])
        t_ce = (time.perf_counter() - t0) / max(len(split_claims), 1)

        # переранжирование не меняет множество кандидатов
        assert all(set(a) == set(b) for a, b in zip(ce_ids, rrf_ids)), "CE изменил кандидатов"

        result[split_name] = {
            "dense": metrics_for(dense, split_claims),
            "bm25": metrics_for(bm, split_claims),
            "rrf": metrics_for(rrf_ids, split_claims),
            "rrf_ce": metrics_for(ce_ids, split_claims),
        }
        result[f"{split_name}_complementarity"] = {
            "both@3": complementarity(dense, bm, split_claims, 3),
            "both@20": complementarity(dense, bm, split_claims, 20),
        }
        result[f"{split_name}_timing"] = {"dense_s": round(t_dense, 5),
                                          "bm25_s": round(t_bm25, 5),
                                          "ce_s": round(t_ce, 5)}
        rankings_out[split_name] = {"dense": dense, "bm25": bm, "rrf": rrf_ids, "rrf_ce": ce_ids}
        print(f"[{split_name}] dense MRR@3={result[split_name]['dense']['mrr@3']:.3f} "
              f"bm25={result[split_name]['bm25']['mrr@3']:.3f} "
              f"rrf={result[split_name]['rrf']['mrr@3']:.3f} "
              f"rrf_ce={result[split_name]['rrf_ce']['mrr@3']:.3f}")

    winner = choose(result["dev"])
    result["selection"] = {
        "rule": "максимум MRR@3 на dev; при равенстве — Recall@3; затем более простой вариант",
        "chosen": winner,
        "metrics_dev": {v: result["dev"][v] for v in ("bm25", "rrf", "rrf_ce")},
        "commit": H.git("rev-parse", "HEAD"),
        "config_sha256": hashlib.sha256(json.dumps(
            {"encoder": result["encoder"], "reranker": result["reranker"],
             "bm25": result["bm25"]}, sort_keys=True).encode()).hexdigest()[:16],
    }
    print(f"[lr3] выбран вариант: {winner}")

    H.write_json(os.path.join(REPORTS, f"lr3_metrics{tag}.json"), result)
    H.write_json(os.path.join(REPORTS, f"lr3_rankings{tag}.json"), rankings_out)
    H.write_json(os.path.join(REPORTS, f"lr3_selection{tag}.json"), result["selection"])
    print(f"[OK] reports/lr3_metrics{tag}.json")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="LR3: четыре варианта поиска")
    p.add_argument("--encoder", default="auto", choices=["auto", "st", "hash"])
    p.add_argument("--reranker", default="auto", choices=["auto", "ce", "lexical"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    run(a.encoder, a.reranker, a.limit, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
