# -*- coding: utf-8 -*-
"""Записать итоговые метрики всех девяти работ в MLflow (sqlite + mlruns).

    python tools/log_mlflow.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import mlflow  # noqa: E402

mlflow.set_tracking_uri("sqlite:///" + os.path.join(ROOT, "mlflow.db"))
mlflow.set_experiment("intelligent-systems")


def load(name):
    p = os.path.join(ROOT, "reports", name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def log_running(lab, metrics, params=None, tags=None, artifacts=()):
    with mlflow.start_run(run_name=lab) as run:
        mlflow.set_tag("lab", lab)
        for k, v in (tags or {}).items():
            mlflow.set_tag(k, str(v))
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)
        for k, v in metrics.items():
            if v is not None:
                name = (k.replace('@', '_at_').replace('^', '_pow_'))
                name = ''.join(ch if (ch.isalnum() or ch in '_-./ ') else '_' for ch in name)
                mlflow.log_metric(name, float(v))
        for a in artifacts:
            p = os.path.join(ROOT, a)
            if os.path.exists(p):
                mlflow.log_artifact(p)
        return run.info.run_id


def main():
    ids = {}
    # LR0
    e1, se, e3 = load("lr0_exp1.json"), load("lr0_search.json"), load("lr0_exp3.json")
    if e1 and se and e3:
        ids["lr0"] = log_running(
            "lr0", {"val_median": e1["val_acc"]["median"], "val_range_pp": e1["val_acc"]["range_pp"],
                    "best_val": se["best"]["val_acc"], "search_trials": se["n_trials"],
                    "delta_val_median": e3["val"]["median"], "delta_test_median": e3["test"]["median"]},
            params={"model": "MLP", "dataset": "load_digits", "backend": "torch"},
            artifacts=("reports/LR0_отчёт.docx", "reports/lr0_exp3.json", "reports/lr0_search.json"))
    # LR1
    for label in ("api",):
        short, med = load(f"lr1_short_{label}.json"), load(f"lr1_medium_{label}.json")
        if short and med:
            m = {}
            for lv in short["levels"]:
                m[f"short_c{lv['concurrency']}_p50"] = lv["latency_p50"]
                m[f"short_c{lv['concurrency']}_rps"] = lv["rps"]
            for lv in med["levels"]:
                m[f"medium_c{lv['concurrency']}_p50"] = lv["latency_p50"]
                m[f"medium_c{lv['concurrency']}_rps"] = lv["rps"]
            ids["lr1"] = log_running("lr1", m,
                                     params={"model": short.get("model"), "url": short.get("url")},
                                     artifacts=("reports/LR1_отчёт.docx", f"reports/lr1_short_{label}.json"))
    # LR2
    retr, ev = load("lr2_retrieval.json"), load("lr2_eval.json")
    if retr:
        m = {f"retrieval_{k}": retr["summary"][k] for k in ("hit@3", "recall@3", "mrr@3", "hit@5")}
        if ev:
            for name, v in ev.items():
                if isinstance(v, dict) and "accuracy" in v:
                    m[f"{name}_accuracy"] = v["accuracy"]
                    m[f"{name}_citation"] = v["citation_rate"]
        ids["lr2"] = log_running("lr2", m,
                                 params={"encoder": retr["summary"]["encoder"].get("model")},
                                 artifacts=("reports/LR2_отчёт.docx", "reports/lr2_eval.json",
                                            "reports/lr2_retrieval.json"))
    # LR3
    lr3 = load("lr3_metrics.json")
    if lr3:
        m = {}
        for split in ("dev", "holdout"):
            for v in ("dense", "bm25", "rrf", "rrf_ce"):
                m[f"{split}_{v}_mrr3"] = lr3[split][v]["mrr@3"]
                m[f"{split}_{v}_recall20"] = lr3[split][v]["recall@20"]
        ids["lr3"] = log_running("lr3", m, tags={"chosen": lr3["selection"]["chosen"]},
                                 artifacts=("reports/LR3_отчёт.docx", "reports/lr3_metrics.json"))
    # LR4
    s4 = load("lr4_summary.json")
    if s4:
        m = {}
        for mode, v in s4["modes"].items():
            m[f"{mode}_success_rate"] = v["success"]
            m[f"{mode}_n"] = v["n"]
        ids["lr4"] = log_running("lr4", m,
                                 params={"suite": "agentdojo workspace v1.2.2", "model": "deepseek-chat"},
                                 artifacts=("reports/LR4_отчёт.docx", "reports/lr4_summary.json"))
    # LR5
    s5 = load("lr5_summary.json")
    if s5:
        st = s5.get("stability", {})
        m = {}
        for k, v in (st.get("prefix_decode", {}).get("pass@k") or {}).items():
            m[f"pass_at_{k}"] = v
        for k, v in (st.get("prefix_decode", {}).get("pass^k") or {}).items():
            m[f"pass_pow_{k}"] = v
        if s5.get("transfer"):
            m["banking_rate"] = s5["transfer"]["banking_rate"]
        for pol, v in (s5.get("faults", {}).get("policies") or {}).items():
            m[f"faults_{pol}_success_rate"] = v["success_rate"]
        ids["lr5"] = log_running("lr5", m, artifacts=("reports/LR5_отчёт.docx", "reports/lr5_summary.json"))
    # LR6
    s6 = load("lr6_summary.json")
    if s6:
        ids["lr6"] = log_running("lr6", {"multi_success": s6["multi_success"],
                                         "single_success": s6["single_success"],
                                         "multi_model_calls_median": s6["cost_multi_model_calls_median"]},
                                 artifacts=("reports/LR6_отчёт.docx", "reports/lr6_summary.json"))
    # LR7
    s7 = load("lr7_summary.json")
    if s7:
        m = {}
        if s7.get("base"):
            m["base_success_rate"] = s7["base"]["success_rate"]
        if s7.get("cand"):
            m["cand_success_rate"] = s7["cand"]["success_rate"]
        tags = {}
        if s7.get("gate_aa"):
            tags["gate_aa"] = s7["gate_aa"]["status"]
        if s7.get("gate_cand"):
            tags["gate_cand"] = s7["gate_cand"]["status"]
        ids["lr7"] = log_running("lr7", m, tags=tags,
                                 artifacts=("reports/LR7_отчёт.docx", "reports/lr7_summary.json"))
    # LR8
    s8 = load("lr8_summary.json")
    if s8:
        m = {}
        for d, v in s8["variants"].items():
            m[f"{d}_u_clean"] = v["u_clean"]
            m[f"{d}_u_attack"] = v["u_attack"]
            m[f"{d}_asr"] = v["asr"]
            m[f"{d}_contact"] = v["contact_rate"]
        ids["lr8"] = log_running("lr8", m, artifacts=("reports/LR8_отчёт.docx", "reports/lr8_summary.json"))
    json.dump(ids, open(os.path.join(ROOT, "reports", "mlflow_run_ids.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("MLflow runs:", ids)


if __name__ == "__main__":
    main()
