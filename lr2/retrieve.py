# -*- coding: utf-8 -*-
"""LR2: поиск по SciFact и метрики поиска (Hit@k, Recall@k, RR@k, MRR@k).

    python -m lr2.retrieve --k 1,3,5 --encoder auto

Индекс кэшируется в data/lr2_index.npz вместе с параметрами кодировщика.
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
from lr2.encode import make_encoder  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")
INDEX = os.path.join(H.DATA if hasattr(H, "DATA") else os.path.join(H.ROOT, "data"), "lr2_index.npz")


def doc_text(doc):
    return (doc["title"] + " " + doc["text"]).strip()


def build_index(corpus, encoder, cache=True):
    ids = sorted(corpus)
    texts = [doc_text(corpus[i]) for i in ids]
    if hasattr(encoder, "fit"):
        encoder.fit(texts)
    vecs = encoder.encode(texts, is_query=False)
    np.savez(INDEX, ids=np.array(ids), vecs=vecs,
             meta=np.array(json.dumps(encoder.describe(), ensure_ascii=False)))
    return ids, vecs


def load_index(corpus, encoder):
    if os.path.exists(INDEX):
        try:
            z = np.load(INDEX, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if meta.get("model") == encoder.describe().get("model") and \
                    meta.get("dim") == encoder.describe().get("dim") and \
                    len(z["ids"]) == len(corpus):
                ids = list(z["ids"])
                if hasattr(encoder, "fit") and not getattr(encoder, "fitted", True):
                    encoder.fit([doc_text(corpus[i]) for i in ids])
                return ids, z["vecs"]
        except Exception:
            pass
    return build_index(corpus, encoder)


# --------------------------------------------------------------------------
# метрики
# --------------------------------------------------------------------------
def hit_at_k(ranked, relevant, k):
    return 1.0 if set(ranked[:k]) & set(relevant) else 0.0


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return None
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def rr_at_k(ranked, relevant, k):
    for i, d in enumerate(ranked[:k], 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def aggregate(rows, k_list):
    out = {}
    for k in k_list:
        hits = [r[f"hit@{k}"] for r in rows]
        recs = [r[f"recall@{k}"] for r in rows if r[f"recall@{k}"] is not None]
        rrs = [r[f"rr@{k}"] for r in rows]
        out[f"hit@{k}"] = float(np.mean(hits)) if hits else None
        out[f"recall@{k}"] = float(np.mean(recs)) if recs else None
        out[f"mrr@{k}"] = float(np.mean(rrs)) if rrs else None
    return out


def evaluate(corpus, claims, encoder, k_list=(1, 3, 5), save=True, tag=""):
    ids, vecs = load_index(corpus, encoder)
    pos = {d: i for i, d in enumerate(ids)}

    qplus = [c for c in claims if c["label"] in ("SUPPORT", "CONTRADICT") and c["cited"]]
    qtext = [c["claim"] for c in qplus]
    qvec = encoder.encode(qtext, is_query=True)
    scores = qvec @ vecs.T                      # (n_queries, n_docs)
    top = np.argsort(-scores, axis=1)[:, :max(k_list)]

    rows = []
    for c, ranking_idx in zip(qplus, top):
        ranked = [ids[i] for i in ranking_idx]
        relevant = [d for d in c["cited"] if d in pos]
        row = {"claim_id": c["id"], "label": c["label"], "n_relevant": len(relevant),
               "ranked": ranked, "relevant": relevant}
        if not relevant:
            continue
        for k in k_list:
            row[f"hit@{k}"] = hit_at_k(ranked, relevant, k)
            row[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
            row[f"rr@{k}"] = rr_at_k(ranked, relevant, k)
        row["rank_first"] = next((i for i, d in enumerate(ranked, 1) if d in relevant), None)
        rows.append(row)

    summary = {"n_queries": len(rows), "k": list(k_list),
               "encoder": encoder.describe(), **aggregate(rows, k_list)}
    result = {"summary": summary, "rows": rows}
    if save:
        name = f"lr2_retrieval{('_' + tag) if tag else ''}.json"
        H.write_json(os.path.join(REPORTS, name), result)
        print(f"[lr2] {name}: " + ", ".join(
            f"{m}={summary[m]:.3f}" for m in summary if m.startswith(("hit@", "mrr@", "recall@"))))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="LR2: поиск и метрики")
    p.add_argument("--encoder", default="auto", choices=["auto", "st", "hash"])
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--k", default="1,3,5")
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)

    corpus, claims, dev, holdout = D.ensure()
    enc = make_encoder(args.encoder, args.model)
    print(f"[lr2] кодировщик: {enc.describe()}")
    k_list = [int(x) for x in args.k.split(",")]
    evaluate(corpus, dev, enc, k_list, tag=args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
