# -*- coding: utf-8 -*-
"""Проверки реализации LR3 (п. 3.3 методички).

    python -m lr3.checks
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import harness as H  # noqa: E402
from lr3.bm25 import BM25, tokenize  # noqa: E402
from lr3.fusion import rrf_fuse  # noqa: E402

REPORTS = os.path.join(H.ROOT, "reports")


def check_bm25_hand():
    """Три коротких документа: слово дважды > слово один раз; чужой запрос — пусто."""
    docs = [("a", "alpha beta beta gamma"),
            ("b", "alpha beta gamma"),
            ("c", "delta epsilon zeta")]
    bm = BM25().fit(docs)
    res = bm.search("beta", k=3)
    assert [d for d, _ in res] == ["a", "b"], res
    assert bm.search("omega", k=3) == []
    assert tokenize("The Beta, beta!") == ["beta", "beta"]
    return "BM25: документ с двумя вхождениями выше, чужой запрос пуст"


def check_rrf_toy():
    """Документ с рангами 1 и 4 обходит документ, который был первым только в одном."""
    a = ["x1", "y1", "z1", "d1"]
    b = ["x1", "d1"]
    fused = rrf_fuse([a, b], depth=20)
    ids = [d for d, _ in fused]
    assert ids.index("d1") < ids.index("z1"), ids
    score_d = dict(fused)["d1"]
    score_x = dict(fused)["x1"]
    assert abs(score_x - (1 / 61 + 1 / 61)) < 1e-12
    assert abs(score_d - (1 / 64 + 1 / 62)) < 1e-12
    return "RRF: вклады 1/(60+rank) складываются, документ из двух списков поднимается"


def check_dense_matches_lr2():
    """Первые пять результатов Dense совпадают с сохранёнными в ЛР2."""
    path = os.path.join(REPORTS, "lr2_retrieval.json")
    if not os.path.exists(path):
        return "пропущено: нет reports/lr2_retrieval.json (сначала прогоните ЛР2)"
    old = json.load(open(path, encoding="utf-8"))
    new = os.path.join(REPORTS, "lr3_rankings.json")
    if not os.path.exists(new):
        return "пропущено: нет reports/lr3_rankings.json (сначала прогоните LR3)"
    lr3 = json.load(open(new, encoding="utf-8"))
    by_id = {r["claim_id"]: r for r in old["rows"]}
    # lr3 хранит выдачи по всем 90 утверждениям dev в порядке отсортированных id;
    # сопоставляем по claim_id, а не по позиции
    split_path = os.path.join(ROOT, "data", "lr2_split.json")
    dev_ids = json.load(open(split_path, encoding="utf-8"))["dev_ids"]
    index = {cid: i for i, cid in enumerate(dev_ids)}
    checked = 0
    for claim_id, row in by_id.items():
        if claim_id not in index:
            continue
        ranking = lr3["dev"]["dense"][index[claim_id]]
        assert ranking[:5] == row["ranked"][:5], claim_id
        checked += 1
    return f"Dense: первые 5 результатов совпали с ЛР2 на {checked} утверждениях"


def main():
    print("== проверки LR3 ==")
    for name, fn in (("BM25 вручную", check_bm25_hand),
                     ("RRF на игрушечном примере", check_rrf_toy),
                     ("Dense = ЛР2", check_dense_matches_lr2)):
        print(f"  [ok] {name}: {fn()}")
    print("все проверки пройдены")


if __name__ == "__main__":
    main()
