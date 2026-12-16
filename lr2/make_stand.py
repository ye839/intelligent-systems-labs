# -*- coding: utf-8 -*-
"""Синтетический стенд в формате SciFact — проверка пайплайна без данных.

    python -m lr2.make_stand --out data/scifact_stand

Создаёт корпус и 60 утверждений (20 SUPPORT, 20 CONTRADICT, 20 NOINFO)
в формате официального SciFact: у каждого утверждения с меткой есть
документ-свидетельство, в котором ровно одно предложение-обоснование
с нужными номерами. Стенд нужен, чтобы прогнать поиск, метрики, сборку
контекста и отчёт, не скачивая корпус.
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TOPICS = [
    ("vitamin D", "deficiency", "bone density", "fracture risk", "supplement"),
    ("statin therapy", "cholesterol", "cardiovascular events", "placebo", "adherence"),
    ("influenza vaccine", "elderly", "antibody titers", "season", "response"),
    ("sleep duration", "cognition", "memory", "adults", "decline"),
    ("coffee intake", "mortality", "cohort", "participants", "follow-up"),
    ("exercise", "depressive symptoms", "trial", "improvement", "adherence"),
]


def filler_doc(doc_id, words, rng):
    a, b, c = rng.sample(words, 3)
    text = (f"We examined whether {a} influences {b} in a prospective cohort of adults. "
            f"Participants with higher {a} showed changes in {b} after adjustment. "
            f"Additional analyses concerned {c} and are reported separately.")
    return {"_id": doc_id, "title": f"{a.capitalize()} and {b}: a cohort study", "text": text}


def make(out_dir, n_docs=300, seed=7):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    docs, claims = [], []

    # 1) документы-свидетельства: по одному на утверждение с меткой
    gold_docs = []
    for i in range(40):
        ti = i % len(TOPICS)
        a, b, c, d, e = TOPICS[ti]
        n = i // 20
        if n == 0:      # SUPPORT: прямое подтверждение
            sent = f"In the cohort, higher {a} was associated with lower {b}."
            label = "SUPPORT"
        else:           # CONTRADICT: обратное утверждение
            sent = f"In the trial, higher {a} did not reduce {b} and increased {c}."
            label = "CONTRADICT"
        doc = {"_id": f"{200000 + i}", "title": f"{a.capitalize()} and {b}",
               "text": (f"We studied {a} in relation to {b} among adults. {sent} "
                        f"Effects on {c} were secondary. Follow-up was two years.")}
        docs.append(doc)
        gold_docs.append((doc, label, ti))
        claims.append({"id": str(100000 + i),
                       "claim": (f"Higher {a} is associated with lower {b}." if n == 0
                                 else f"Higher {a} does not affect {b}."),
                       "evidence": {doc["_id"]: [{"sentences": [1], "label": label}]},
                       "cited_doc_ids": [doc["_id"]]})

    # 2) утверждения NOINFO: тема есть, свидетельства в корпусе нет
    for j in range(20):
        words = TOPICS[j % len(TOPICS)]
        claims.append({"id": str(100100 + j),
                       "claim": f"The effect of {words[0]} on unrelated outcomes is unknown.",
                       "evidence": {}, "cited_doc_ids": []})

    # 3) документы-помехи
    while len(docs) < n_docs:
        ti = len(docs) % len(TOPICS)
        docs.append(filler_doc(f"{300000 + len(docs)}", TOPICS[ti], rng))

    rng.shuffle(docs)
    with open(os.path.join(out_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "claims_dev.jsonl"), "w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"[stand] {out_dir}: {len(docs)} документов, {len(claims)} утверждений "
          f"(40 с меткой, 20 NOINFO)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "data", "scifact_stand"))
    p.add_argument("--docs", type=int, default=300)
    a = p.parse_args()
    make(a.out, a.docs)
