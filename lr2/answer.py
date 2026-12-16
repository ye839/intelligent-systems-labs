# -*- coding: utf-8 -*-
"""LR2: прогон режимов LLM-only / RAG / Oracle и запись results.jsonl.

    python -m lr2.answer --mode rag --k 3 --url http://127.0.0.1:11434/v1 --model qwen2.5:7b
    python -m lr2.answer --mode llm_only --stub noinfo      # проверка пайплайна
    python -m lr2.answer --mode rag --k 3 --stub echo

Режимы:
  llm_only — модели даётся только утверждение;
  rag      — утверждение + контекст из top-k документов (бюджет 2048 токенов);
  oracle   — эталонное свидетельство вместо поиска (только SUPPORT/CONTRADICT).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from common.openai_client import Client  # noqa: E402
from lr2 import data as D  # noqa: E402
from lr2 import pipeline as P  # noqa: E402
from lr2.encode import make_encoder  # noqa: E402
from lr2.retrieve import load_index  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


class StubReader:
    """Детерминированный «читатель» для проверки конвейера без модели."""

    def __init__(self, kind="noinfo"):
        self.kind = kind

    def chat(self, messages, max_tokens=128, temperature=0.0, stream=False, response_format=None):
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if self.kind == "noinfo":
            obj = {"label": "NOINFO", "doc_id": None, "sentences": []}
        else:
            doc_id, first = None, None
            for line in user.splitlines():
                if line.startswith("<doc id="):
                    doc_id = line.split("id=")[1].rstrip(">")
                    break
            for line in user.splitlines():
                if line.startswith("[0] "):
                    first = 0
                    break
            obj = {"label": "SUPPORT", "doc_id": doc_id, "sentences": [first] if doc_id else []}
        return {"latency": 0.001, "ttft": None, "text": json.dumps(obj),
                "prompt_tokens": P.est_tokens(user), "completion_tokens": 12,
                "ok": True, "error": None}


def retrieve_top(encoder, corpus, claim, k):
    ids, vecs = load_index(corpus, encoder)
    q = encoder.encode([claim], is_query=True)
    scores = (q @ vecs.T)[0]
    top = np.argsort(-scores)[:k]
    return [ids[i] for i in top]


def run(mode="rag", k=3, budget=P.BUDGET_TOKENS, limit=None, url=None, model=None,
        stub=None, encoder_kind="auto", series=None, temperature=0.0, max_tokens=128):
    corpus, claims, dev, _ = D.ensure()
    if mode == "oracle":
        dev = [c for c in dev if c["label"] in ("SUPPORT", "CONTRADICT")]
    if limit:
        dev = dev[:limit]

    enc = None
    if mode == "rag":
        enc = make_encoder(encoder_kind)

    client = StubReader(stub) if stub else Client(url, model)

    series = series or f"lr2_{mode}" + (f"_k{k}" if mode == "rag" else "") + (f"_{stub}" if stub else "")
    run_dir = H.Run(series=series,
                    config={"mode": mode, "k": k, "budget": budget, "temperature": temperature,
                            "max_tokens": max_tokens,
                            "encoder": enc.describe() if enc else None},
                    seed=0, git_info={"commit": None, "dirty": True},
                    extra_meta={"mode": mode, "k": k})

    rows = []
    t0 = time.perf_counter()
    for i, claim in enumerate(dev, 1):
        entry = {"claim_id": claim["id"], "claim": claim["claim"], "gold_label": claim["label"],
                 "gold_cited": claim["cited"], "mode": mode, "k": k}
        if mode == "oracle":
            doc_id, evidence = P.gold_evidence(claim, corpus)
            text = evidence or ""
            entry.update({"doc_id_gold": doc_id, "context": text})
            messages = [{"role": "system", "content": P.SYSTEM_ORACLE},
                        {"role": "user", "content": P.user_message_oracle(claim["claim"], text)}]
            entry["passed_docs"] = [doc_id] if doc_id else []
        elif mode == "llm_only":
            messages = [{"role": "system", "content": P.SYSTEM_LLM_ONLY},
                        {"role": "user", "content": P.user_message_llm_only(claim["claim"])}]
            entry["passed_docs"] = []
        else:
            ranked = retrieve_top(enc, corpus, claim["claim"], k)
            context, passed, passed_sents, used = P.build_context(
                ranked, corpus, budget=budget, claim_text=claim["claim"])
            entry.update({"found_docs": ranked, "passed_docs": passed,
                          "passed_sentences": {d: sorted(s) for d, s in passed_sents.items()},
                          "context_tokens": used, "context": context})
            messages = [{"role": "system", "content": P.SYSTEM_RAG},
                        {"role": "user", "content": P.user_message_rag(claim["claim"], context)}]

        if stub:
            resp = client.chat(messages)
        else:
            resp = client.safe_chat(messages, max_tokens=max_tokens, temperature=temperature,
                                    stream=False)
        entry["raw"] = resp.get("text", "")
        entry["ok_call"] = bool(resp.get("ok"))
        entry["latency_s"] = resp.get("latency")
        entry["prompt_tokens"] = resp.get("prompt_tokens") or P.est_tokens(
            " ".join(m["content"] for m in messages))
        parsed, err = P.parse_answer(entry["raw"]) if resp.get("ok") else (None, resp.get("error"))
        entry["parse_error"] = err
        if parsed:
            entry["pred_label"] = parsed["label"]
            entry["pred_doc"] = parsed["doc_id"]
            entry["pred_sentences"] = parsed["sentences"]
        rows.append(entry)
        if i % 10 == 0:
            print(f"   {i}/{len(dev)}")

    wall = time.perf_counter() - t0
    with open(run_dir.path("results.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    metrics = {"mode": mode, "k": k, "n": len(rows), "wall_sec": round(wall, 1),
               "n_ok_call": sum(1 for r in rows if r["ok_call"]),
               "n_parsed": sum(1 for r in rows if r.get("pred_label"))}
    H.write_json(run_dir.path("metrics.json"), metrics)
    run_dir.complete(metrics)
    print(f"[lr2] {run_dir.run_id}: {len(rows)} записей, {wall:.1f} с, "
          f"разобрано {metrics['n_parsed']}/{metrics['n']}")
    return run_dir.run_id, rows


def main(argv=None):
    p = argparse.ArgumentParser(description="LR2: прогон режима")
    p.add_argument("--mode", default="rag", choices=["rag", "llm_only", "oracle"])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--budget", type=int, default=P.BUDGET_TOKENS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1"))
    p.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5:7b"))
    p.add_argument("--stub", default=None, choices=["noinfo", "echo"])
    p.add_argument("--encoder", default="auto", choices=["auto", "st", "hash"])
    p.add_argument("--series", default=None)
    a = p.parse_args(argv)
    run(mode=a.mode, k=a.k, budget=a.budget, limit=a.limit, url=a.url, model=a.model,
        stub=a.stub, encoder_kind=a.encoder, series=a.series)
    return 0


if __name__ == "__main__":
    sys.exit(main())
