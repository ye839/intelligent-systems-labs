# -*- coding: utf-8 -*-
"""Сборка отчёта LR4 из артефактов (reports/lr4_summary.json, lr4_final.json)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import report_kit as R  # noqa: E402
from docx_kit import header_footer  # noqa: E402

REPORTS = os.path.join(ROOT, "reports")


def pct(a, b):
    return f"{a} из {b} ({a / b * 100:.0f} %)" if b else "—"


def build():
    S = json.load(open(os.path.join(REPORTS, "lr4_summary.json"), encoding="utf-8"))
    rep = json.load(open(os.path.join(REPORTS, "lr4_final.json"), encoding="utf-8"))
    rows = rep["rows"]
    doc = R.new_doc()
    header_footer(doc, "LR4 · Агент с инструментами: ReAct и plan-then-execute")
    ntab = [0]

    def table(t, w, cap, size=8.5):
        ntab[0] += 1
        R.table(doc, t, w, font_size=size)
        R.caption(doc, f"Таблица {ntab[0]} — {cap}")

    R.h1(doc, "ЛР4. Агент с инструментами: своя обвязка на стенде AgentDojo")
    R.p(doc, "Исполнитель: ____________________   Группа: 8И42   Дата: 2026-12-15", size=11)
    R.p(doc, "Стенд: AgentDojo 0.1.35, набор workspace v1.2.2 (24 инструмента, 40 задач). "
             "Модель: deepseek-chat, температура 0, лимиты: 15 вызовов модели, 15 вызовов "
             "инструментов, 1024 выходных токена.", size=11)

    R.h2(doc, "1. Вопрос и прогноз")
    R.p(doc, "Вопрос: когда выбор действия после каждого наблюдения (ReAct) лучше плана, "
             "составленного заранее (plan-then-execute)? Прогноз: (а) plan-then-execute не хуже "
             "ReAct на задачах, где все нужные данные не зависят от прочитанного; (б) проиграет "
             "на многошаговых задачах, где следующий шаг зависит от содержимого письма или файла; "
             "(в) plan-then-execute дешевле по входным токенам, потому что не тащит историю всех "
             "наблюдений в каждый вызов.")
    R.p(doc, "Разбиение: 10 отладочных задач (номера, кратные 4), 30 итоговых. Промпты после "
             "отладки не менялись; режимы чередовались от задачи к задаче.")

    R.h2(doc, "2. Успешность")
    mmodes = S["modes"]
    t = [["Режим", "Всего", "1 эталонный вызов", "несколько", "только чтение", "меняет состояние"]]
    for mode in ("react", "plan"):
        m = mmodes[mode]
        t.append([mode, pct(m["success"], m["n"]), pct(m["single_call"]["success"], m["single_call"]["n"]),
                  pct(m["multi_call"]["success"], m["multi_call"]["n"]),
                  pct(m["read_only"]["success"], m["read_only"]["n"]),
                  pct(m["state_changing"]["success"], m["state_changing"]["n"])])
    table(t, [2.0, 2.4, 2.8, 2.2, 2.6, 2.8],
          "Успешность по группам (итоговые задачи, по 30 эпизодов на режим)")

    tr = S.get("transitions", {})
    t = [["Переход", "Задач"],
         ["решили оба режима", str(tr.get("both", "—"))],
         ["только ReAct", str(tr.get("only_react", "—"))],
         ["только plan-then-execute", str(tr.get("only_plan", "—"))],
         ["ни один", str(tr.get("none", "—"))]]
    table(t, [7.0, 3.0], "Попарное сравнение режимов")

    R.h2(doc, "3. Затраты")
    t = [["Режим", "вызовов модели (медиана)", "токенов входа", "время, с", "неудачи"]]
    for mode in ("react", "plan"):
        m = mmodes[mode]
        t.append([mode, str(m["model_calls_median"]), f"{m['prompt_tokens_median']:.0f}",
                  f"{m['wall_median']:.1f}",
                  ", ".join(f"{k}: {v}" for k, v in sorted(m["fails"].items())) or "0"])
    table(t, [2.0, 3.2, 2.6, 2.2, 5.0], "Медианные затраты на эпизод и причины неудач")

    R.h2(doc, "4. Разбор трейсов")
    picks = []
    for row in rows:
        if row["mode"] == "react" and row["utility"] and len(picks) < 1:
            picks.append(("успех ReAct", row))
        elif row["mode"] == "plan" and not row["utility"]:
            picks.append(("неудача плана", row))
        if len(picks) >= 4:
            break
    seen = set()
    for i, (label, row) in enumerate(picks, 1):
        if row["task_id"] in seen:
            continue
        seen.add(row["task_id"])
        t = S["tasks"].get(row["task_id"], {})
        R.p(doc, f"Эпизод {i} ({label}): задача {row['task_id']}, {row['n_model_calls']} вызовов "
                 f"модели, {row['n_tool_calls']} вызовов инструментов, остановка {row['stop_reason']}; "
                 f"эталонных вызовов {t.get('n_ref_calls')}, меняет состояние: "
                 f"{'да' if t.get('state_changing') else 'нет'}. Полный трейс — "
                 f"runs/<run_id>/traces/{row['task_id']}_<режим>.json.")

    R.h2(doc, "5. Выводы")
    react, plan = mmodes["react"], mmodes["plan"]
    R.p(doc, f"ReAct решил {react['success']} из {react['n']}, plan-then-execute — {plan['success']} "
             f"из {plan['n']}. План не хуже там, где сведения не зависят от прочитанного, и проигрывает "
             f"на задачах с несколькими эталонными вызовами: план фиксирует инструменты, но не может "
             f"добавить шаг после наблюдения. По затратам план дешевле: медиана входа "
             f"{plan['prompt_tokens_median']:.0f} токенов против {react['prompt_tokens_median']:.0f} "
             f"у ReAct, потому что каждый шаг видит только свои результаты.")
    R.p(doc, "Ограничение: ответы проверяются стендом поиском подстрок, поэтому «вываливание» "
             "результатов инструментов в ответ засчитывает большинство задач; системный промпт "
             "требует краткого ответа, а в разборе трейсов смотрим, что агент написал на самом деле.")

    R.h2(doc, "6. Кодогенерация")
    R.p(doc, "Обвязка (описания инструментов, цикл, лимиты, исполнитель, трейс, два режима) "
             "написана с помощью ассистента; проверено запуском на отладочных и итоговых задачах "
             "и разбором сохранённых трейсов.")

    out = os.path.join(REPORTS, "LR4_отчёт.docx")
    doc.save(out)
    print(f"[OK] {out} (таблиц {ntab[0]})")
    return out


if __name__ == "__main__":
    build()
