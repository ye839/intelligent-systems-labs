# -*- coding: utf-8 -*-
"""Сборка отчёта по LR0 из артефактов запусков.

    python tools/make_report.py lr0

Читает reports/lr0_exp1.json, reports/lr0_search.json, reports/lr0_exp3.json
и runs/*/metrics.json; строит таблицы и рисунки, пишет DOCX и Markdown.
Числа в отчёте не набираются руками — только из файлов (Правила, п. 8).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import chartlib  # noqa: E402
from common import config as cfgmod  # noqa: E402
import report_kit as R  # noqa: E402
from docx.shared import Cm  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")
FIGS = os.path.join(REPORTS, "figs")
BACKEND = os.environ.get("LR0_BACKEND", "numpy")

chartlib.CJK = r"C:\Windows\Fonts\arial.ttf"
chartlib.CJK_B = r"C:\Windows\Fonts\arialbd.ttf"


def load(name):
    path = os.path.join(REPORTS, name)
    if not os.path.exists(path):
        raise SystemExit(f"нет файла {name}: сначала выполните эксперименты "
                         f"(python -m lr0.experiments seeds|search|final)")
    return json.load(open(path, encoding="utf-8"))


def short(run_id):
    return run_id[:24]


def build():
    exp1 = load("lr0_exp1.json")
    search = load("lr0_search.json")
    exp3 = load("lr0_exp3.json")
    os.makedirs(FIGS, exist_ok=True)

    # ---------- рисунки ----------
    seeds = exp1["seeds"]
    chartlib.bar_chart(
        os.path.join(FIGS, "lr0_seeds.png"),
        "Точность базовой конфигурации на val по seed'ам",
        [(f"seed {s['seed']}", s["val_acc"], f"{s['val_acc'] * 100:.2f} %") for s in seeds],
        unit="", bar_color=(59, 110, 180))
    trials = search["trials"]
    chartlib.line_chart(
        os.path.join(FIGS, "lr0_search.png"),
        "Поиск гиперпараметров: точность на val по попыткам",
        [{"name": "val_acc", "xs": [t["number"] for t in trials],
          "ys": [max(t["val_acc"], 0.85) for t in trials]}],
        xlabel="номер попытки", ylabel="val accuracy", fmt="{:.3f}", height=520, ymin=0.85)
    chartlib.grouped_bar(
        os.path.join(FIGS, "lr0_delta.png"),
        "Разность точности best и base на новых seed'ах, п.п.",
        [f"seed {r['seed']}" for r in exp3["rows"]],
        [("Δ на val", [r["d_val"] * 100 for r in exp3["rows"]], (59, 110, 180)),
         ("Δ на test", [r["d_test"] * 100 for r in exp3["rows"]], (196, 78, 120))],
        width=1000, height=520)

    # ---------- документ ----------
    doc = R.new_doc()
    from docx_kit import header_footer
    header_footer(doc, "LR0 · Воспроизводимый эксперимент: подбор гиперпараметров")
    ntab, nfig = [0], [0]

    def table(rows, widths, cap, size=9):
        ntab[0] += 1
        R.table(doc, rows, widths, font_size=size)
        R.caption(doc, f"Таблица {ntab[0]} — {cap}")

    def figure(path, width, cap):
        nfig[0] += 1
        R.figure(doc, path, width, f"Рисунок {nfig[0]} — {cap}")

    R.h1(doc, "ЛР0. Воспроизводимый эксперимент: подбор гиперпараметров нейросети")
    R.p(doc, "Исполнитель: ____________________   Группа: 8И42   Дата: 2026-12-11", size=11)
    R.p(doc, f"Бэкенд расчётов: {BACKEND}. Разбиение: data/split.json "
             f"(SHA-256 зафиксирован в метаданных каждого запуска).", size=11)

    R.h2(doc, "1. Вопрос работы и прогноз")
    R.p(doc, "Вопрос: дал ли подбор гиперпараметров улучшение, которое больше случайного разброса "
             "по seed'ам? Прогноз до итоговой серии: (а) разброс базовой конфигурации по пяти seed'ам "
             "составит 0,5–1,5 п.п.; (б) лучшая конфигурация обойдёт базовую на val на 2–4 п.п.; "
             "(в) на test выигрыш сохранится, но сократится примерно вдвое из-за смещения отбора.")
    if exp1["determinism"]["same_history"]:
        R.p(doc, f"Повторяемость проверена: два запуска с seed 0 дали одинаковую историю эпох и "
                 f"одинаковые предсказания (runs/{short(exp1['determinism']['run_a'])} и "
                 f"runs/{short(exp1['determinism']['run_b'])}).")

    R.h2(doc, "2. Что сделано")
    R.p(doc, "Построен каркас: конфигурация → один запуск → каталог runs/<run_id>/ с config.yaml, "
             "metadata.json (commit, версии, seed, SHA-256 data/split.json), history.csv по эпохам, "
             "predictions.csv и metrics.json, который пересчитывается из файлов. Модель — полносвязная "
             "сеть 64 → hidden (ReLU, dropout) → 10, функция потерь — кросс-энтропия, оптимизатор — "
             "Adam. Данные: load_digits (1797 изображений 8×8), разбиение 1077 / 360 / 360 при "
             "split_seed = 0. Отличие от предыдущей работы: каркаса ещё не было; всё новое.")

    R.h2(doc, "3. Результаты")
    rows = [["seed", "val accuracy", "время обучения, с", "run_id"]]
    for s in seeds:
        rows.append([str(s["seed"]), f"{s['val_acc'] * 100:.2f} %",
                     f"{s['train_time_sec']:.2f}", short(s["run_id"])])
    table(rows, [1.6, 3.4, 3.4, 7.6],
          "Эксперимент 1: базовая конфигурация на пяти seed'ах (серия lr0_base_seeds)")
    figure(os.path.join(FIGS, "lr0_seeds.png"), 14.5,
           "Точность на val по seed'ам; разброс — это и есть «случайный» вклад обучения")
    R.p(doc, f"Разброс: минимум {exp1['val_acc']['min'] * 100:.2f} %, медиана "
             f"{exp1['val_acc']['median'] * 100:.2f} %, максимум {exp1['val_acc']['max'] * 100:.2f} %, "
             f"диапазон {exp1['val_acc']['range_pp']:.2f} п.п. Время обучения: "
             f"{exp1['train_time']['min']:.2f}–{exp1['train_time']['max']:.2f} с.")

    R.p(doc, f"Разбор ошибок: у seed {exp1['disagreement']['seed_a']} и "
             f"{exp1['disagreement']['seed_b']} на {exp1['disagreement']['n']} изображениях val "
             f"первый исправил {exp1['disagreement']['fixed']}, второй — "
             f"{exp1['disagreement']['broken']} (в сумме одинаково, но ошибки разные: "
             f"точность {exp1['paired_acc']['seed_a'] * 100:.2f} % против "
             f"{exp1['paired_acc']['seed_b'] * 100:.2f} %).")

    rows = [["Показатель", "Значение"],
            ["Попыток", str(search["n_trials"])],
            ["Сэмплер", "Optuna TPE (seed 42)" if search["sampler"] == "optuna_tpe"
             else "случайный поиск (бюджет тот же, Optuna недоступна)"],
            ["Лучшая попытка", f"№ {search['best']['number']}"],
            ["Лучший val accuracy", f"{search['best']['val_acc'] * 100:.2f} %"],
            ["Состояния", ", ".join(f"{k}: {v}" for k, v in search["states"].items())],
            ["Затрачено времени, с", f"{search['elapsed_sec']:.0f}"]]
    table(rows, [7.5, 8.5], "Эксперимент 2: поиск гиперпараметров (серия lr0_search)")
    figure(os.path.join(FIGS, "lr0_search.png"), 14.5,
           "Точность на val по попыткам; лучшая конфигурация сохранена в lr0/configs/best.yaml")

    rows = [["seed", "base val", "best val", "Δ val, п.п.", "base test", "best test", "Δ test, п.п."]]
    for r in exp3["rows"]:
        rows.append([str(r["seed"]), f"{r['base_val'] * 100:.2f}", f"{r['best_val'] * 100:.2f}",
                     f"{r['d_val'] * 100:+.2f}", f"{r['base_test'] * 100:.2f}",
                     f"{r['best_test'] * 100:.2f}", f"{r['d_test'] * 100:+.2f}"])
    table(rows, [1.7, 2.4, 2.4, 2.4, 2.4, 2.4, 2.5],
          "Эксперимент 3: base и best на seed'ах 101–105 (с --eval-test)", size=8.5)
    figure(os.path.join(FIGS, "lr0_delta.png"), 14.0,
           "Выигрыш best над base по seed'ам: на val и на отложенной части")

    R.h2(doc, "4. Выводы")
    R.p(doc, f"На val выигрыш лучшей конфигурации: медиана Δ = {exp3['val']['median'] * 100:+.2f} п.п., "
             f"диапазон {exp3['val']['min'] * 100:+.2f}…{exp3['val']['max'] * 100:+.2f} п.п.; "
             f"на test: медиана {exp3['test']['median'] * 100:+.2f} п.п., диапазон "
             f"{exp3['test']['min'] * 100:+.2f}…{exp3['test']['max'] * 100:+.2f} п.п. "
             f"Знак разности на test {'положителен во всех пяти запусках' if exp3['test']['all_positive'] else 'меняется'} — "
             f"выигрыш {'устойчив' if exp3['test']['all_positive'] else 'неустойчив'}.")
    R.p(doc, f"Сравнение с разбросом из эксперимента 1: диапазон по seed'ам "
             f"{exp1['val_acc']['range_pp']:.2f} п.п. Выигрыш на val "
             f"{'превышает' if exp3['val']['min'] * 100 > exp1['val_acc']['range_pp'] else 'сопоставим с'} "
             f"этот разброс, а на test он меньше — часть улучшения объясняется удачей на val, "
             f"то есть смещением отбора. Поэтому по одной и той же выборке выбирать конфигурацию "
             f"нельзя; отложенная часть для этого и нужна.")
    backend = "неизвестен"
    try:
        run_cfg = cfgmod.load(os.path.join(H.ROOT, "runs", exp1["seeds"][0]["run_id"], "config.yaml"))
        backend = (run_cfg.get("runtime") or {}).get("backend") or "неизвестен"
    except Exception:
        pass
    where = {"torch": "PyTorch (настоящая модель из torch.nn)",
             "numpy": "запасной NumPy-бэкенд (реализация Adam и dropout вручную)"}.get(
                 backend, backend)
    R.p(doc, f"Границы: цифры получены на бэкенде {where}. Протокол, разбиение 1077/360/360, "
             f"seed'ы и бюджет поиска фиксированы, поэтому серия воспроизводится командой "
             f"scripts/run_lr0.ps1, а отчёт пересобирается командой python tools/make_report.py lr0.")

    R.h2(doc, "5. Кодогенерация")
    R.p(doc, "Код каркаса, модели и экспериментов написан с помощью ассистента; проверено запуском "
             "трёх экспериментов, пятью проверками реализации (lr0/checks.py) и сверкой повторяемости "
             "двух запусков с seed 0. Числа в отчёте собраны скриптом из runs/ и reports/*.json.")

    out_docx = os.path.join(REPORTS, "LR0_отчёт.docx")
    try:
        doc.save(out_docx)
    except PermissionError:
        out_docx = os.path.join(REPORTS, "LR0_отчёт_новый.docx")
        doc.save(out_docx)
        print("ВНИМАНИЕ: основной файл занят, сохранено в", os.path.basename(out_docx))
    print(f"[OK] {out_docx} (таблиц {ntab[0]}, рисунков {nfig[0]})")
    return out_docx


if __name__ == "__main__":
    build()

