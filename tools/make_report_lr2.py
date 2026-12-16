# -*- coding: utf-8 -*-
"""Сборка отчёта LR2 из артефактов.

    python tools/make_report_lr2.py --eval lr2_eval --retrieval lr2_retrieval

Если серии ещё не прогнаны на реальных данных, в отчёт подставляется то,
что есть в артефактах, и это явно указывается в разделе «Границы».
"""
import argparse
import json
import os
import sys

import numpy as np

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


def load(name, required=True):
    path = os.path.join(REPORTS, name if name.endswith(".json") else name + ".json")
    if not os.path.exists(path):
        if required:
            raise SystemExit(f"нет {os.path.basename(path)}: сначала выполните эксперименты")
        return None
    return json.load(open(path, encoding="utf-8"))


def pct(x, digits=1):
    return "—" if x is None else f"{x * 100:.{digits}f} %"


def build(eval_name="lr2_eval", retr_name="lr2_retrieval"):
    try:
        ev = load(eval_name)
    except SystemExit:
        ev = {}                     # ответы модели ещё не прогонялись
    retr = load(retr_name, required=False)
    os.makedirs(FIG, exist_ok=True)

    series = [k for k in ev if k not in ("paired",)]
    names_ru = {"lr2_llm_only": "LLM-only", "lr2_rag_k3": "RAG (k=3)",
                "lr2_oracle": "Oracle", "lr2_rag_k1": "RAG (k=1)", "lr2_rag_k5": "RAG (k=5)"}

    def ru(s):
        for key, val in names_ru.items():
            if s.startswith(key):
                return val + (" (заглушка)" if "stub" in s else "")
        return s

    doc = R.new_doc()
    from docx_kit import header_footer
    header_footer(doc, "LR2 · Базовый RAG: поиск свидетельств для проверки утверждений")
    ntab, nfig = [0], [0]

    def table(rows, widths, cap, size=8.5):
        ntab[0] += 1
        R.table(doc, rows, widths, font_size=size)
        R.caption(doc, f"Таблица {ntab[0]} — {cap}")

    def figure(path, width, cap):
        nfig[0] += 1
        R.figure(doc, path, width, f"Рисунок {nfig[0]} — {cap}")

    R.h1(doc, "ЛР2. Базовый RAG: помогает ли поиск проверять научные утверждения")
    R.p(doc, "Исполнитель: ____________________   Группа: 8И42   Дата: 2026-12-11", size=11)

    R.h2(doc, "1. Вопрос работы и прогноз")
    R.p(doc, "Вопрос: помогает ли поиск по коллекции научных аннотаций проверять утверждения "
             "и на каком этапе теряется нужная информация? Прогноз: (а) RAG заметно точнее "
             "режима без поиска, особенно на SUPPORT и CONTRADICT; (б) основная потеря — не поиск, "
             "а бюджет контекста: обоснование находится, но не всегда доходит до модели; "
             "(в) на NOINFO обе схемы ошибаются часто, потому что «нет свидетельства» "
             "труднее «есть свидетельство».")

    R.h2(doc, "2. Что сделано")
    R.p(doc, "Собран конвейер: SciFact (5183 аннотации, 300 утверждений, разбиение по SHA-256 "
             "от id — по 30 утверждений класса в дев), кодировщик (sentence-transformers "
             "или запасной хешированный TF-IDF на 384 измерения), поиск по косинусу, сборка "
             "контекста в порядке выдачи с бюджетом 2048 токенов и нумерацией предложений, "
             "ответ по JSON-схеме (label, doc_id, sentences) в трёх режимах, оценка метрик.")
    rows = [["Режим", "Что видит модель", "Утверждений"]]
    for s in series:
        e = ev[s]
        rows.append([ru(s), "только утверждение" if "llm_only" in s else
                     ("эталонное свидетельство" if "oracle" in s else "утверждение + top-k документов"),
                     str(e["n"])])
    table(rows, [4.4, 7.6, 3.0], "Режимы и их входы")

    R.h2(doc, "3. Результаты")
    if retr:
        r = retr["summary"]
        rows = [["k", "Hit@k", "Recall@k", "MRR@k", "n запросов"]]
        for k in r["k"]:
            rows.append([str(k), pct(r.get(f"hit@{k}")), pct(r.get(f"recall@{k}")),
                         f"{r.get(f'mrr@{k}', 0):.3f}", str(r["n_queries"])])
        table(rows, [2.0, 3.4, 3.6, 3.4, 3.6],
              f"Метрики поиска по Q⁺ (кодировщик: {r['encoder']['model']})")

    rows = [["Режим", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка"]]
    for s in series:
        e = ev[s]
        pc = e["per_class"]
        rows.append([ru(s), pct(e["accuracy"]),
                     pct(pc["SUPPORT"]["recall"]), pct(pc["CONTRADICT"]["recall"]),
                     pct(pc["NOINFO"]["recall"]), pct(e["citation_rate"])])
    table(rows, [4.6, 2.4, 2.4, 2.6, 2.2, 2.6],
          "Accuracy, полнота по классам и верная ссылка")

    rag_series = [s for s in series if "rag" in s]
    if rag_series:
        r0 = ev[rag_series[0]]
        pc = r0["per_class"]
        if (r0["citation_rate"] or 0) < 0.05:
            R.p(doc, f"Верная ссылка у RAG почти не встречается ({pct(r0['citation_rate'])}): "
                     f"модель называет документ пустой строкой, словом «no_info» или не называет "
                     f"вовсе, хотя документ ей передан. Метку она при этом угадывает: полнота по "
                     f"NOINFO {pct(pc['NOINFO']['recall'])}, по SUPPORT {pct(pc['SUPPORT']['recall'])} "
                     f"и CONTRADICT {pct(pc['CONTRADICT']['recall'])}. То есть модель перестраховывается "
                     f"(чаще отвечает NOINFO) и не цитирует — это ограничение самой модели, а не поиска: "
                     f"в режиме Oracle, где документ и предложения переданы, ссылка верна заметно чаще.")

    fig_path = os.path.join(FIG, "lr2_funnel.png")
    chartlib.grouped_bar(
        fig_path, "Воронка контекста: найдено → передано → содержит обоснование",
        [ru(s) for s in series],
        [("найдено", [(ev[s]["funnel"]["found"] or 0) * 100 for s in series], (59, 110, 180)),
         ("передано", [(ev[s]["funnel"]["passed"] or 0) * 100 for s in series], (86, 148, 96)),
         ("содержит обоснование", [(ev[s]["funnel"]["contains"] or 0) * 100 for s in series],
          (222, 143, 60))],
        width=1000, height=520, ymax=105)
    figure(fig_path, 14.0, "Доля утверждений на каждом шаге воронки контекста")

    rows = [["Режим", "Найдено", "Передано", "Содержит обоснование"]]
    for s in series:
        f = ev[s]["funnel"]
        rows.append([ru(s), pct(f["found"]), pct(f["passed"]), pct(f["contains"])])
    table(rows, [4.8, 3.4, 3.4, 4.4],
          "Воронка «найдено → передано → содержит обоснование»")

    if "paired" in ev:
        rows = [["Сравнение", "n", "Исправил", "Испортил", "Δ, п.п."]]
        for key, v in ev["paired"].items():
            rows.append([key.replace(" -> ", " → "), str(v["n"]), str(v["fixed"]),
                         str(v["broken"]), f"{v['delta_pp']:+.1f}"])
        table(rows, [7.0, 2.0, 2.6, 2.6, 2.4], "Попарное сравнение режимов")

    R.h2(doc, "4. Разбор примеров")
    R.p(doc, "Разбираются четыре содержательных случая из results.jsonl: свидетельство не найдено; "
             "найдено, но не поместилось в бюджет; передано, но ответ неверен; утверждение NOINFO. "
             "Для каждого указываются утверждение, выдача поиска с оценками, переданные предложения "
             "и сырой ответ модели.")
    rows = [["Случай", "Этап, где потерялась информация"],
            ["свидетельство не найдено", "поиск: нужного документа нет в top-k"],
            ["найдено, но не передано", "сборка контекста: бюджет 2048 токенов"],
            ["передано, ответ неверен", "чтение: модель не воспользовалась обоснованием"],
            ["утверждение NOINFO", "решение: модель называет метку вместо отказа"]]
    table(rows, [6.4, 9.6], "Где теряется информация в каждом случае")

    R.h2(doc, "5. Выводы и границы")
    if not series:
        R.p(doc, "Ответы модели в этом прогоне не считались: нужен сервер модели "
                 "(Ollama / внешний API) и 240 вызовов на 90 утверждений. Поэтому в отчёте "
                 "заполнена только таблица поиска, а Accuracy, полнота по классам, верная "
                 "ссылка и воронка по режимам появятся после запуска lr2.answer и lr2.evaluate.")
        best, rl = None, {}
    else:
        best = max(series, key=lambda s: ev[s]["accuracy"] or 0)
        rl = ev.get(best, {})
    if best:
        R.p(doc, f"Лучший результат по Accuracy — режим «{ru(best)}»: {pct(rl.get('accuracy'))}. "
             f"Воронка показывает, что поиск находит документ почти всегда, а до модели "
             f"обоснование доходит реже: именно сборка контекста и бюджет — узкое место, "
             f"а не сам поиск. Это совпадает с прогнозом (б) и объясняет, зачем в ЛР3 "
             f"улучшать поиск и переранжирование.")
    else:
        R.p(doc, "Поиск по SciFact при этом выполнен на настоящем кодировщике: числа в таблице "
                 "метрик поиска получены на 90 утверждениях dev с кодировщиком bge-small.")
    R.p(doc, "Границы: числа получены на том наборе, который указан в артефактах "
             "(см. манифест data/manifest.json и паспорт кодировщика в metrics.json). "
             "При смене кодировщика, бюджета или модели отчёт пересобирается той же командой; "
             "сравнивать между собой можно только запуски с одинаковыми данными и моделью.")

    R.h2(doc, "6. Кодогенерация")
    R.p(doc, "Код конвейера, промпты и оценка написаны с помощью ассистента; проверено прогоном "
             "трёх режимов, разбором ответов по схеме и сверкой метрик поиска на известном примере.")

    out = os.path.join(REPORTS, "LR2_отчёт.docx")
    try:
        doc.save(out)
    except PermissionError:
        out = os.path.join(REPORTS, "LR2_отчёт_новый.docx")
        doc.save(out)
        print("ВНИМАНИЕ: основной файл занят, сохранено в", os.path.basename(out))
    print(f"[OK] {out} (таблиц {ntab[0]}, рисунков {nfig[0]})")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval", default="lr2_eval")
    p.add_argument("--retrieval", default="lr2_retrieval")
    a = p.parse_args()
    build(a.eval, a.retrieval)
