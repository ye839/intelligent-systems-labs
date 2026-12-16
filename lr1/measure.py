# -*- coding: utf-8 -*-
"""LR1: замеры времени ответа и пропускной способности сервера модели.

    python -m lr1.measure --scenario lr1/scenarios/short.yaml \
        --url http://127.0.0.1:11434/v1 --model qwen2.5:7b --levels 1,2,4,8

Один уровень параллелизма — одна серия запусков (runs/<run_id>/), в metrics.json
попадают все запланированные запросы, включая неуспешные (Правила, п. 6).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from common import config as cfgmod  # noqa: E402
from common.openai_client import Client  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def percentile(values, q):
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def run_level(client, scenario, concurrency, n_requests, warmup, max_tokens):
    messages = [{"role": "user", "content": scenario["prompt"]}]
    # прогрев: первые запросы не входят в статистику (Правила, п. 7)
    for _ in range(warmup):
        client.safe_chat(messages, max_tokens=max_tokens, stream=True)

    series = f"lr1_{scenario['name']}_c{concurrency}"
    run = H.Run(series=series,
                config={"scenario": scenario, "concurrency": concurrency,
                        "n_requests": n_requests, "warmup": warmup,
                        "max_tokens": max_tokens},
                seed=0, git_info={"commit": None, "dirty": True},
                extra_meta={"concurrency": concurrency})
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(
            lambda _: client.safe_chat(messages, max_tokens=max_tokens, stream=True),
            range(n_requests)))

    wall = time.perf_counter() - t_start
    ok = [r for r in results if r["ok"]]
    lat = [r["latency"] for r in ok]
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    out_tokens = [r["completion_tokens"] for r in ok if r["completion_tokens"]]

    for i, r in enumerate(results):
        run.append_csv("requests.csv",
                       ["i", "ok", "latency_s", "ttft_s", "out_tokens", "error"],
                       [i, int(r["ok"]),
                        "" if r["latency"] is None else f"{r['latency']:.4f}",
                        "" if r["ttft"] is None else f"{r['ttft']:.4f}",
                        "" if r["completion_tokens"] is None else r["completion_tokens"],
                        (r["error"] or "").replace(",", ";")])

    metrics = {
        "scenario": scenario["name"], "concurrency": concurrency,
        "n_planned": n_requests, "n_ok": len(ok), "n_failed": n_requests - len(ok),
        "latency_p50": percentile(lat, 0.5), "latency_p90": percentile(lat, 0.9),
        "latency_p99": percentile(lat, 0.99),
        "latency_mean": sum(lat) / len(lat) if lat else None,
        "latency_min": min(lat) if lat else None, "latency_max": max(lat) if lat else None,
        "ttft_p50": percentile(ttft, 0.5), "ttft_mean": sum(ttft) / len(ttft) if ttft else None,
        "out_tokens_mean": sum(out_tokens) / len(out_tokens) if out_tokens else None,
        "wall_sec": wall,
        "rps": len(ok) / wall if wall > 0 else None,
        "out_tokens_per_sec": sum(out_tokens) / wall if wall > 0 and out_tokens else None,
        "max_tokens": max_tokens,
    }
    H.write_json(run.path("metrics.json"), metrics)
    run.complete(metrics)
    return run.run_id, metrics


def main(argv=None):
    p = argparse.ArgumentParser(description="LR1: замеры инференса")
    p.add_argument("--scenario", default="lr1/scenarios/short.yaml")
    p.add_argument("--url", default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1"))
    p.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen2.5:7b"))
    p.add_argument("--levels", default="1,2,4,8")
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--label", default=None, help="суффикс имени сводного файла")
    args = p.parse_args(argv)

    scenario = cfgmod.load(os.path.join(H.ROOT, args.scenario))
    client = Client(args.url, args.model)
    ok, err = client.health()
    if not ok:
        raise SystemExit(f"сервер модели недоступен: {err}\n"
                         f"проверьте --url и --model (например, Ollama: "
                         f"http://127.0.0.1:11434/v1, qwen2.5:7b)")
    print(f"[lr1] сервер {args.url}, модель {args.model}, сценарий {scenario['name']}")

    levels = [int(x) for x in args.levels.split(",")]
    rows = []
    for c in levels:
        run_id, m = run_level(client, scenario, c, args.requests, args.warmup, args.max_tokens)
        rows.append({"concurrency": c, "run_id": run_id, **m})
        print(f"   c={c}: p50={m['latency_p50']:.2f} с, RPS={m['rps']:.2f}, "
              f"токенов/с={m['out_tokens_per_sec']:.1f}, ошибок {m['n_failed']}")

    os.makedirs(REPORTS, exist_ok=True)
    name = f"lr1_{scenario['name']}{'_' + args.label if args.label else ''}.json"
    H.write_json(os.path.join(REPORTS, name), {
        "experiment": "lr1", "scenario": scenario["name"], "url": args.url,
        "model": args.model, "levels": rows, "requests": args.requests,
        "warmup": args.warmup, "max_tokens": args.max_tokens,
    })
    print(f"[OK] reports/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
