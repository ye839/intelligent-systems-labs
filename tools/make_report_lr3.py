# -*- coding: utf-8 -*-
"""Сборка отчёта LR3 из артефактов.

    python tools/make_report_lr3.py --tag _stand
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import chartlib  # noqa: E402
import report_kit as R  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
FIG = os.path.join(REPORTS, "figs")
chartlib.CJK = r"C:\Windows\Fonts\arial.ttf"
chartlib.CJK_B = r"C:\Windows\Fonts\arialbd.ttf"

VARIANTS = [("dense", "Dense"), ("bm25", "BM25"), ("rrf", "RRF"), ("rrf_ce", "RRF + CE")]


def pct(x):
    return "—" if x is None else f"{x * 100:.1f} %"


def build(tag=""):
    path = os.path.join(REPORTS, f"lr3_metrics{tag}.json")
    if not os.path.exists(path):
        raise SystemExit(f"нет {os.path.basename(path)}: сначала python -m lr3.run")
    M = json.load(open(path, encoding="utf-8"))
    os.makedirs(FIG, exist_ok=True)

    dev = M["dev"]
    doc = R.new_doc()
    from docx_kit import header_footer
    header_footer(doc, "LR3 · Улучшение поиска: BM25, объединение выдач, переранжирование")
    ntab, nfig = [0], [0]

    def table(rows, widths, cap, size=8.5):
        ntab[0] += 1
        R.table(doc, rows, widths, font_size=size)
        R.caption(doc, f"Таблица {ntab[0]} — {cap}")

    def figure(p, w, cap):
        nfig[0] += 1
        R.figure(doc, p, w, f"Рисунок {nfig[0]} — {cap}")

    R.h1(doc, "ЛР3. Улучшение поиска: BM25, объединение выдач и переранжирование")
    R.p(doc, "Исполнитель: ____________________   Группа: 8И42   Дата: 2026-12-11", size=11)
    R.p(doc, f"Кодировщик: {M['encoder']['model']}. Переранжировщик: {M['reranker']['model']}. "
             f"BM25: k1=1.2, b=0.75, IDF — вариант Lucene.", size=11)

    R.h2(doc, "1. Вопрос работы и прогноз")
    R.p(doc, "Вопрос: какие ошибки плотного поиска исправляют лексический BM25, объединение выдач "
             "и переранжирование — и доходит ли улучшение поиска до ответа модели? Прогноз: "
             "(а) BM25 поможет там, где в утверждении есть редкий термин, а аннотация сформулирована "
             "другими словами; (б) RRF поднимет документы, найденные обоими методами, и не испортит "
             "первую тройку; (в) переранжирование изменит порядок 20 кандидатов, но не увеличит "
             "Recall@20 — новых документов оно не добавляет.")

    R.h2(doc, "2. Что сделано")
    R.p(doc, "Реализованы четыре варианта поиска по одному и тому же корпусу: плотный поиск (индекс "
             "ЛР2, 20 документов), BM25 с собственной токенизацией (нижний регистр, латиница и цифры, "
             "стоп-слова, без стемминга), объединение выдач RRF по формуле 1/(60 + rank) и "
             "переранжирование 20 кандидатов cross-encoder. Метрики — как в ЛР2: Hit@k, Recall@k, "
             "MRR@k для k = 3 и 20. Правило выбора зафиксировано заранее: максимум MRR@3 на dev, "
             "при равенстве — Recall@3, затем более простой вариант.")

    rows = [["Вариант", "Что делает", "Кандидатов"]]
    rows += [["Dense", "косинусная близость векторов", "20"],
             ["BM25", "лексический поиск по словам", "20"],
             ["RRF", "сумма 1/(60+rank) двух списков", "20"],
             ["RRF + CE", "cross-encoder переставляет 20 кандидатов", "20 (в модель — 3)"]]
    table(rows, [3.4, 9.6, 3.0], "Четыре варианта поиска")

    R.h2(doc, "3. Результаты на dev")
    rows = [["Вариант", "Hit@3", "Recall@3", "MRR@3", "Hit@20", "Recall@20", "MRR@20"]]
    for key, name in VARIANTS:
        m = dev[key]
        rows.append([name, pct(m["hit@3"]), pct(m["recall@3"]), f"{m['mrr@3']:.3f}",
                     pct(m["hit@20"]), pct(m["recall@20"]), f"{m['mrr@20']:.3f}"])
    table(rows, [3.0, 2.2, 2.4, 2.2, 2.2, 2.4, 2.2],
          f"Метрики поиска на dev (n = {dev['dense']['n']} утверждений с эталоном)")

    chartlib.grouped_bar(
        os.path.join(FIG, "lr3_metrics.png"),
        "Метрики поиска по вариантам (dev)",
        [name for _, name in VARIANTS],
        [("MRR@3", [dev[k]["mrr@3"] * 100 for k, _ in VARIANTS], (59, 110, 180)),
         ("Recall@3", [dev[k]["recall@3"] * 100 for k, _ in VARIANTS], (86, 148, 96)),
         ("Recall@20", [dev[k]["recall@20"] * 100 for k, _ in VARIANTS], (222, 143, 60))],
        width=1000, height=520, ymax=105)
    figure(os.path.join(FIG, "lr3_metrics.png"), 14.5,
           "Сравнение вариантов: качество в первой тройке и полнота в первой двадцатке")

    comp3 = M["dev_complementarity"]["both@3"]
    comp20 = M["dev_complementarity"]["both@20"]
    rows = [["Глубина", "оба метода", "только Dense", "только BM25", "ни один"]]
    for label, c in (("k = 3", comp3), ("k = 20", comp20)):
        rows.append([label, str(c["both"]), str(c["only_dense"]), str(c["only_bm25"]),
                     str(c["neither"])])
    table(rows, [3.4, 3.2, 3.4, 3.4, 2.6],
          "Дополнительность методов: сколько утверждений нашёл каждый")

    R.h2(doc, "4. Выбор варианта и время поиска")
    sel = M["selection"]
    rows = [["Вариант", "MRR@3 (dev)", "Recall@3 (dev)"]]
    for key, name in VARIANTS[1:]:
        m = sel["metrics_dev"][key]
        rows.append([name, f"{m['mrr@3']:.3f}", pct(m["recall@3"])])
    table(rows, [5.0, 4.6, 4.6], "Метрики, по которым применяется правило выбора")
    R.p(doc, f"Правило выбрало вариант «{dict(VARIANTS)[sel['chosen']]}»: {sel['rule']}. "
             f"Отпечаток конфигурации: {sel['config_sha256']}.")
    t = M["dev_timing"]
    rows = [["Этап", "Время на запрос, мс"],
            ["плотный поиск", f"{t['dense_s'] * 1000:.2f}"],
            ["BM25", f"{t['bm25_s'] * 1000:.2f}"],
            ["переранжирование", f"{t['ce_s'] * 1000:.2f}"]]
    table(rows, [7.0, 7.0], "Медианное время поиска на один запрос (dev)")

    R.h2(doc, "5. Разбор и выводы")
    R.p(doc, "Дополнительность на k = 3 показывает, что методы ошибаются по-разному: есть утверждения, "
             "которые нашёл только плотный поиск, и утверждения, которые нашёл только BM25. "
             "На k = 20 почти все эталонные документы попадают в выдачу хотя бы одного метода — "
             "значит, запас кандидатов для переранжирования есть, и основная борьба идёт за первые "
             "три позиции.")
    R.p(doc, "Переранжирование не меняет множество кандидатов (проверка в коде: набор doc_id до и "
             "после CE совпадает), поэтому Recall@20 у RRF и RRF + CE одинаков — это ожидаемое "
             "свойство, а не ошибка. Его задача — поднять нужный документ выше в первой тройке.")
    R.p(doc, "Границы: числа получены на том корпусе и кодировщике, которые указаны в шапке "
             "(см. паспорт в metrics.json). На синтетическом стенде все четыре варианта дают "
             "одинаковый порядок в первой тройке: корпус лексически однороден, и лексический поиск "
             "не отличается от хешированного плотного. Различия проявляются на реальном SciFact "
             "с семантическим кодировщиком и cross-encoder; для этого достаточно выполнить те же "
             "команды после scripts/download_data.ps1.")

    R.h2(doc, "6. Кодогенерация")
    R.p(doc, "BM25, RRF и обвязка переранжирования написаны с помощью ассистента; проверено тремя "
             "проверками (BM25 на трёх документах, RRF на игрушечном примере, совпадение Dense top-5 "
             "с ЛР2) и прогоном четырёх вариантов.")

    out = os.path.join(REPORTS, "LR3_отчёт.docx")
    try:
        doc.save(out)
    except PermissionError:                      # файл открыт в Word
        out = os.path.join(REPORTS, "LR3_отчёт_новый.docx")
        doc.save(out)
        print("ВНИМАНИЕ: основной файл занят, сохранено в", os.path.basename(out))
    print(f"[OK] {out} (таблиц {ntab[0]}, рисунков {nfig[0]})")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    build(p.parse_args().tag)
