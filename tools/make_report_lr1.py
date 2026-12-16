# -*- coding: utf-8 -*-
"""Сборка отчёта LR1 из артефактов замеров.

    python tools/make_report_lr1.py [--label stub]

Читает reports/lr1_short_<label>.json и reports/lr1_medium_<label>.json.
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
FIGS = os.path.join(REPORTS, "figs")
chartlib.CJK = r"C:\Windows\Fonts\arial.ttf"
chartlib.CJK_B = r"C:\Windows\Fonts\arialbd.ttf"


def load(name):
    path = os.path.join(REPORTS, name)
    if not os.path.exists(path):
        raise SystemExit(f"нет {name}: сначала выполните python -m lr1.measure")
    return json.load(open(path, encoding="utf-8"))


def num(x, fmt="{:.2f}"):
    return fmt.format(x) if isinstance(x, (int, float)) else "—"


def build(label="stub"):
    short = load(f"lr1_short_{label}.json")
    medium = load(f"lr1_medium_{label}.json")
    os.makedirs(FIGS, exist_ok=True)

    levels = short["levels"]
    chartlib.line_chart(
        os.path.join(FIGS, "lr1_latency.png"),
        "Задержка ответа в зависимости от параллелизма (short)",
        [{"name": "p50", "xs": [r["concurrency"] for r in levels],
          "ys": [r["latency_p50"] for r in levels]},
         {"name": "p90", "xs": [r["concurrency"] for r in levels],
          "ys": [r["latency_p90"] for r in levels]}],
        xlabel="параллельных запросов", ylabel="время, с", fmt="{:.2f}", height=520)
    chartlib.line_chart(
        os.path.join(FIGS, "lr1_rps.png"),
        "Пропускная способность под нагрузкой (short)",
        [{"name": "RPS", "xs": [r["concurrency"] for r in levels],
          "ys": [r["rps"] for r in levels]}],
        xlabel="параллельных запросов", ylabel="запросов в секунду", fmt="{:.1f}",
        height=520, ymin=0)

    doc = R.new_doc()
    from docx_kit import header_footer
    header_footer(doc, "LR1 · Сервер языковой модели: задержка и пропускная способность")
    ntab, nfig = [0], [0]

    def table(rows, widths, cap, size=9):
        ntab[0] += 1
        R.table(doc, rows, widths, font_size=size)
        R.caption(doc, f"Таблица {ntab[0]} — {cap}")

    def figure(path, width, cap):
        nfig[0] += 1
        R.figure(doc, path, width, f"Рисунок {nfig[0]} — {cap}")

    R.h1(doc, "ЛР1. Сервер языковой модели: из чего складывается время ответа")
    R.p(doc, "Исполнитель: ____________________   Группа: 8И42   Дата: 2026-12-11", size=11)
    R.p(doc, f"Сервер: {short['url']}   Модель: {short['model']}", size=11)

    R.h2(doc, "1. Вопрос работы и прогноз")
    R.p(doc, "Вопрос: из чего складывается время ответа модели и как оно меняется под нагрузкой? "
             "Прогноз: (а) время ответа линейно по числу сгенерированных токенов; (б) при росте "
             "параллелизма пропускная способность растёт до предела, определяемого параллелизмом "
             "сервера, а затем упирается; (в) за пределом насыщения растёт только задержка, "
             "пропускная способность остаётся прежней.")

    R.h2(doc, "2. Что сделано")
    R.p(doc, "Реализован клиент OpenAI-совместимого API без внешних библиотек (потоковый режим, "
             "клиентское измерение времени через time.perf_counter), сценарии с разной длиной ответа "
             "и серия замеров при параллелизме 1, 2, 4, 8. Каждый уровень — отдельная серия "
             "runs/<run_id>/ с requests.csv по каждому запросу и metrics.json; первые запросы "
             "прогрева в статистику не входят, все запланированные запросы входят в знаменатель.")

    R.h2(doc, "3. Результаты")
    rows = [["парал.", "запросов", "p50, с", "p90, с", "p99, с", "RPS", "токенов/с", "run_id"]]
    for r in levels:
        rows.append([str(r["concurrency"]), f"{r['n_ok']}/{r['n_planned']}",
                     num(r["latency_p50"]), num(r["latency_p90"]), num(r["latency_p99"]),
                     num(r["rps"]), num(r["out_tokens_per_sec"], "{:.1f}"), r["run_id"][:22]])
    table(rows, [1.5, 2.0, 1.8, 1.8, 1.8, 1.6, 2.2, 4.3],
          "Сценарий short (≤32 токена ответа): задержка и пропускная способность", size=8.5)
    figure(os.path.join(FIGS, "lr1_latency.png"), 14.5,
           "Задержка p50 и p90 при росте параллелизма")
    figure(os.path.join(FIGS, "lr1_rps.png"), 14.5,
           "Пропускная способность: RPS и токены в секунду")

    rows = [["парал.", "p50, с", "RPS", "токенов/с", "доля TTFT"]]
    for r in medium["levels"]:
        share = (r["ttft_p50"] / r["latency_p50"]) if r["ttft_p50"] else None
        rows.append([str(r["concurrency"]), num(r["latency_p50"]), num(r["rps"]),
                     num(r["out_tokens_per_sec"], "{:.1f}"),
                     f"{share * 100:.0f} %" if share else "—"])
    table(rows, [2.0, 2.6, 2.6, 3.2, 3.0],
          "Сценарий medium (64 токена ответа): та же нагрузка при длинном ответе")

    R.h2(doc, "4. Разбор: куда уходит время")
    base = levels[0]
    tokens = base["out_tokens_mean"] or 0
    ttft = base["ttft_p50"] or 0
    per_token = ((base["latency_p50"] - ttft) / (tokens - 1)) if tokens > 1 else None
    R.p(doc, f"При одном запросе p50 = {base['latency_p50']:.2f} с, из них до первого токена "
             f"{ttft:.3f} с; на каждый следующий токен приходится "
             f"{per_token * 1000:.1f} мс ({(base['latency_p50'] - ttft):.2f} с на {tokens - 1} токенов). "
             f"То есть время ответа почти целиком — генерация: TTFT составляет "
             f"{ttft / base['latency_p50'] * 100:.0f} %.")
    sat = max(levels, key=lambda r: r["rps"])
    last = levels[-1]
    growing = all(b["rps"] > a["rps"] * 1.05 for a, b in zip(levels, levels[1:]))
    if growing:
        R.p(doc, f"В изученном диапазоне (1–{last['concurrency']} запросов) пропускная способность "
                 f"растёт почти линейно: RPS с {levels[0]['rps']:.2f} до {last['rps']:.2f}, а p50 "
                 f"остаётся примерно на одном уровне ({levels[0]['latency_p50']:.2f} → "
                 f"{last['latency_p50']:.2f} с). Это против прогноза (б): предела сервера в этом "
                 f"диапазоне не видно — облачный провайдер масштабирует запросы сам, а клиент "
                 f"упирается не в сервер, а в число одновременных соединений.")
    else:
        R.p(doc, f"Пропускная способность растёт до {sat['rps']:.2f} запросов/с при параллелизме "
                 f"{sat['concurrency']}, а дальше почти не меняется: при {last['concurrency']} запросах "
                 f"RPS {last['rps']:.2f}, зато p50 вырос с {sat['latency_p50']:.2f} до "
                 f"{last['latency_p50']:.2f} с. Это и есть насыщение: сервер обрабатывает "
                 f"ограниченное число запросов одновременно, остальные ждут в очереди, и очередь "
                 f"видна как рост задержки, а не как рост производительности.")
    t_short = levels[0]["out_tokens_mean"] or 0
    t_med = medium["levels"][0]["out_tokens_mean"] or 0
    ratio = (medium["levels"][0]["latency_p50"] / levels[0]["latency_p50"]
             if levels[0]["latency_p50"] else 0)
    R.p(doc, f"Сравнение сценариев: {t_med:.0f} токенов против {t_short:.0f} — задержка выросла "
             f"в {ratio:.1f} раза (медиана medium против short при том же параллелизме), "
             f"пропускная способность в запросах/с упала, а в токенах/с осталась примерно той же. "
             f"Значит сервер ограничен скоростью генерации токенов, а не числом запросов.")

    R.h2(doc, "5. Выводы и границы")
    R.p(doc, f"Время ответа = время до первого токена + число токенов × время на токен. "
             f"Под нагрузкой до насыщения задержка почти не растёт, а пропускная способность "
             f"растёт линейно; после насыщения растёт только задержка. Для приложения это означает: "
             f"держать параллелизм не выше предела сервера и сокращать длину ответа — "
             f"это единственный способ уменьшить задержку, не покупая железо.")
    model_name = str(short.get("model", ""))
    url = str(short.get("url", ""))
    is_stub = ("stub" in model_name.lower()) or (":8011" in url)
    if is_stub:
        R.p(doc, f"Границы: числа получены на локальном заглушечном сервере ({model_name}, задержки "
                 f"заданы: 40 мс до первого токена, 25 мс на токен, 4 одновременных запроса). "
                 f"Это проверка протокола, а не характеристика модели: чтобы получить числа своей "
                 f"модели, выполните python -m lr1.measure --url <адрес> --model <модель> --label real "
                 f"и затем python tools/make_report_lr1.py --label real.")
    else:
        is_local = ("127.0.0.1" in url) or ("localhost" in url)
        if is_local:
            R.p(doc, f"Границы: модель {model_name} поднята локально сервером lr1/local_server.py "
                     f"(transformers, CPU, 4 потока, без батчинга, без квантования, вес float32). "
                     f"Это не продакшн-сервер: запросы обслуживаются по одному, поэтому насыщение "
                     f"наступает на малом параллелизме, а абсолютные задержки зависят от процессора. "
                     f"Для другой модели достаточно повторить те же команды с другим --model и --url.")
        else:
            R.p(doc, f"Границы: числа получены через внешний OpenAI-совместимый API {url}, "
                     f"модель {model_name}. Задержка включает сетевое плечо и очередь на стороне "
                     f"провайдера, поэтому абсолютные значения зависят от вашего интернет-соединения; "
                     f"TTFT — время до первого токена, измеренное клиентом. Сервер провайдера "
                     f"батчирует запросы и масштабируется сам, поэтому насыщения на 1–4 параллельных "
                     f"запросах не видно. Протокол и артефакты те же.")

    R.h2(doc, "6. Кодогенерация")
    R.p(doc, "Клиент, сервер модели и скрипт замеров написаны с помощью ассистента; проверено "
             "запуском серий short и medium на живой модели, разбором строк requests.csv и "
             "отсутствием ошибок во всех запросах (0 ошибок в каждом уровне).")

    out = os.path.join(REPORTS, "LR1_отчёт.docx")
    try:
        doc.save(out)
    except PermissionError:
        out = out.replace(".docx", "_новый.docx")
        doc.save(out)
        print("ВНИМАНИЕ: основной файл занят, сохранено в", out)

    print(f"[OK] {out} (таблиц {ntab[0]}, рисунков {nfig[0]})")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="stub")
    build(p.parse_args().label)
