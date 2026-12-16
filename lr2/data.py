import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# -*- coding: utf-8 -*-
"""LR2: данные SciFact — загрузка, разбиение, манифест.

Данные не хранятся в репозитории: их скачивает script/download_data.ps1
(официальный tarball SciFact) и распаковывает в data/scifact/.

    data/scifact/corpus.jsonl       5183 аннотации
    data/scifact/claims_dev.jsonl   300 утверждений с метками и обоснованиями
    data/scifact/claims_train.jsonl для прогрева
"""
import hashlib
import json
import os
import random

from common import harness as H


DATA = os.path.join(H.ROOT, "data")
SCIFACT = os.environ.get("LR2_SCIFACT_DIR", os.path.join(DATA, "scifact"))
CORPUS = os.path.join(SCIFACT, "corpus.jsonl")
CLAIMS_DEV = os.path.join(SCIFACT, "claims_dev.jsonl")
SPLIT = os.path.join(DATA, "lr2_split.json")
MANIFEST = os.path.join(DATA, "manifest.json")

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus(path=CORPUS):
    docs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                # официальный SciFact: doc_id + abstract[], BEIR: _id + text
                doc_id = d.get("_id", d.get("doc_id"))
                if doc_id is None:
                    continue
                text = d.get("text") or " ".join(d.get("abstract") or [])
                docs[str(doc_id)] = {"id": str(doc_id), "title": d.get("title", ""),
                                     "text": text}
    return docs


def cited_ids(claim):
    """Документы, на которые опирается разметка.

    В SciFact evidence — словарь {doc_id: [ {sentences, label}, ... ]},
    дополнительно может быть поле cited_doc_ids.
    """
    out = {str(x) for x in (claim.get("cited_doc_ids") or [])}
    for doc_id in (claim.get("evidence") or {}):
        out.add(str(doc_id))
    return out


def labels_of(claim):
    labs = set()
    for groups in (claim.get("evidence") or {}).values():
        for item in groups:
            if item.get("label"):
                labs.add(str(item["label"]).upper())
    return labs or {"NOINFO"}


def load_claims(path=CLAIMS_DEV):
    claims = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            labs = labels_of(c)
            label = next(iter(labs)) if len(labs) == 1 else "MIXED"
            claims.append({"id": str(c["id"]), "claim": c["claim"], "label": label,
                           "cited": sorted(cited_ids(c)),
                           "evidence": c.get("evidence") or {}})
    return claims


def make_split(claims, per_class=30, seed=None):
    """Разбиение по правилу из методички: внутри класса — порядок SHA-256 от id.

    Первые `per_class` утверждений каждого класса попадают в дев,
    остальные — в отложенную часть. Seed не нужен: порядок детерминирован.
    """
    by_class = {}
    for c in claims:
        by_class.setdefault(c["label"], []).append(c)
    dev, holdout = [], []
    for label in LABELS:
        pool = by_class.get(label, [])
        pool = sorted(pool, key=lambda c: hashlib.sha256(f"scifact:{c['id']}".encode()).hexdigest())
        dev.extend(pool[:per_class])
        holdout.extend(pool[per_class:])
    dev.sort(key=lambda c: c["id"])
    holdout.sort(key=lambda c: c["id"])
    return dev, holdout


def ensure(per_class=30, seed=42):
    """Проверяет наличие данных, строит разбиение и манифест."""
    for path in (CORPUS, CLAIMS_DEV):
        if not os.path.exists(path):
            raise SystemExit(
                f"нет файла {os.path.relpath(path, H.ROOT)}.\n"
                f"Скачайте данные: powershell -File scripts/download_data.ps1")
    corpus = load_corpus()
    claims = load_claims()
    if len(corpus) != 5183:
        print(f"[lr2] внимание: в корпусе {len(corpus)} документов (ожидается 5183)")
    dev, holdout = make_split(claims, per_class, seed)
    H.write_json(SPLIT, {
        "seed": seed, "per_class": per_class,
        "dev_ids": [c["id"] for c in dev], "holdout_ids": [c["id"] for c in holdout],
        "counts": {"dev": len(dev), "holdout": len(holdout)},
        "by_label": {lab: {"dev": sum(1 for c in dev if c["label"] == lab),
                           "holdout": sum(1 for c in holdout if c["label"] == lab)}
                     for lab in LABELS},
    })
    manifest = {}
    if os.path.exists(MANIFEST):
        manifest = H.read_json(MANIFEST)
    manifest["scifact"] = {
        "source": "allenai/scifact (release latest)",
        "files": {name: sha256(path) for name, path in
                  (("corpus.jsonl", CORPUS), ("claims_dev.jsonl", CLAIMS_DEV))},
        "n_docs": len(corpus), "n_claims": len(claims),
        "split": {"dev": len(dev), "holdout": len(holdout), "per_class": per_class,
                  "seed": seed},
        "rule": "по 30 утверждений каждого класса в дев, остальные — отложенная часть",
    }
    H.write_json(MANIFEST, manifest)
    return corpus, claims, dev, holdout
