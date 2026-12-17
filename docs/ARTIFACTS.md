# Где лежат артефакты

## В репозитории

| Что | Где |
|---|---|
| Код всех 9 работ | `lr0/` … `lr8/`, общий каркас `common/`, генераторы отчётов `tools/` |
| Конфигурации | `lr0/configs/*.yaml`, `lr1/scenarios/*.yaml`, `lr7_manifest_*.json` (в `reports/`) |
| Манифест данных и сплиты | `data/manifest.json`, `data/split.json`, `data/lr2_split.json`, `data/SOURCES.md` |
| Прогнозы (predictions) | `predictions/` — `predictions/lr0/<run_id>.csv` (копия `predictions.csv` из запусков LR0) |
| Отчёты | `reports/LR0_отчёт.docx` … `reports/LR8_отчёт.docx` |
| Сводные числа | `reports/*.json` |
| Рисунки | `reports/figs/` |
| Инструкции | `README.md`, этот файл, `data/SOURCES.md` |

## Артефакты прогонов (в архиве, не в git)

```
artifacts_final.zip
├── runs/            все запуски: config.yaml, metadata.json, history.csv,
│                    predictions.csv, metrics.json, results.jsonl, traces/
├── mlflow.db        sqlite-хранилище MLflow: 9 запусков (по одному на работу)
├── mlruns/          артефакты MLflow (отчёты, сводные JSON)
└── reports/         копия reports/ на момент упаковки
```

Архив лежит рядом с репозиторием:

```
C:\Users\86184\Documents\de\default-workspace\artifacts_final.zip
```

## Посмотреть MLflow

```powershell
cd C:\Users\86184\Documents\de\default-workspace\course\llm_labs
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

Откроется `http://127.0.0.1:5000`, эксперимент **intelligent-systems**, 9 запусков `lr0`…`lr8`.
Идентификаторы запусков — в `reports/mlflow_run_ids.json`.

## Прогоны (runs)

Каждый запуск — отдельный каталог `runs/<run_id>/`:

- `config.yaml` — конфигурация;
- `metadata.json` — версии, seed, SHA-256 данных, статус (`running` → `completed`/`failed`);
- `history.csv` — метрики по эпохам (LR0);
- `predictions.csv` — предсказания (LR0, 161 файл; копии в `predictions/`);
- `metrics.json` — пересчитанные из файлов метрики;
- `results.jsonl` и `traces/` — эпизоды агента (LR2, LR4–LR8).

## Как заново собрать артефакты

```powershell
python -m lr0.experiments seeds
python -m lr0.experiments search --trials 40
python -m lr0.experiments final
python -m lr1.measure --url https://api.deepseek.com --model deepseek-chat --label api
python -m lr2.retrieve --encoder st
python -m lr3.run --encoder st --reranker ce
python -m lr4.run --split final --modes react,plan
python -m lr5.run --exp stability; python -m lr5.run --exp faults; python -m lr5.run --exp transfer
python -m lr6.run
python -m lr7.eval --version base --runs 3
python -m lr8.run
python tools/log_mlflow.py
```
## MLflow: кривые LR0

- Основной эксперимент **intelligent-systems** — 9 сводных run'ов lr0 … lr8.
  В run lr0 дополнительно записаны кривые базовой конфигурации (seed 1):
  	rain_loss, al_loss, al_acc по эпохам — графики видны при открытии run.
- 161 запуск LR0 с пошаговыми метриками лежит в отдельном эксперименте
  **intelligent-systems/lr0-curves** (run'ы вида lr0/lr0_search s0), чтобы основной
  эксперимент не засорялся. Там же параметры конфигурации и history.csv.

Заполняется скриптом 	ools/log_mlflow_lr0_curves.py (идемпотентен: прежние curve-runs удаляет).
- В основном эксперименте есть отдельный run **lr0_best** (тег est=1): параметры лучшего
  trial 4, кривые 	rain_loss, al_loss, al_acc по эпохам (30 точек) и артефакты
  est.yaml, history.csv. Его удобно открывать для демонстрации лучшей конфигурации.
