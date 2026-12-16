# Лабораторные работы курса «Интеллектуальные системы» (LR0–LR3)

Репозиторий содержит каркас воспроизводимых запусков и первые четыре работы практикума.

```
common/          каркас: конфигурации, каталог запуска, метаданные, MLflow-обёртка
lr0/             воспроизводимый эксперимент: подбор гиперпараметров MLP на load_digits
lr1/             сервер языковой модели: задержка и пропускная способность под нагрузкой
lr2/             базовый RAG на SciFact: поиск + ответ со ссылкой
lr3/             улучшение поиска: BM25, объединение выдач, переранжирование, отложенная проверка
data/            split.json и manifest.json (данные не хранятся в репозитории)
runs/            артефакты запусков (в .gitignore)
reports/         отчёты (DOCX/PDF) и сводные JSON
tools/           сборка отчётов и графиков
```

## Установка

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Для LR1 нужен запущенный OpenAI-совместимый сервер (Ollama, llama.cpp или vLLM)
или внешний сервис с ключом; адрес и модель задаются в `lr1/configs/*.yaml`
и переменной окружения с ключом (ключ в репозиторий не попадает).

## LR0: запуск

```powershell
python -m lr0.train --config lr0/configs/base.yaml          # один запуск
python -m lr0.experiments seeds                             # эксперимент 1
python -m lr0.experiments search --trials 40                # эксперимент 2 (Optuna TPE)
python -m lr0.experiments final                             # эксперимент 3
python tools/make_report.py lr0                             # пересобрать отчёт
```

Итоговый запуск выполняется только из закоммиченного кода: при незакоммиченных
изменениях каркас отказывается стартовать (флаг `--allow-dirty` — только для отладки).

Если PyTorch не установлен, каркас можно проверить на запасном бэкенде:

```powershell
python -m lr0.train --config lr0/configs/base.yaml --set runtime.backend=numpy
```

## Артефакты запуска

`runs/<run_id>/`: `config.yaml`, `metadata.json` (commit, версии, seed, SHA-256 данных),
`history.csv` (эпохи), `predictions.csv`, `metrics.json` (пересчитан из файлов).
Все таблицы отчёта строятся скриптом из этих файлов.

## Правила курса

Соблюдаются: раздельные `split_seed` и `seed`, дев/отложенная части, фиксация прогноза
до серии, полный знаменатель, попарное сравнение (исправил/испортил), замеры через
`time.perf_counter` с прогревом, числа в отчёте только из артефактов.

## Статус

| Работа | Код | Запуски | Отчёт |
|---|---|---|---|
| LR0 | готов | PyTorch 2.15, Optuna TPE 40 попыток, MLflow | `reports/LR0_отчёт.docx` |
| LR1 | готов | DeepSeek API (deepseek-chat); локальный Qwen2.5-0.5B — запасной вариант | `reports/LR1_отчёт.docx` |
| LR2 | готов | SciFact 5183 аннотации, bge-small, ответы DeepSeek | `reports/LR2_отчёт.docx` |
| LR3 | готов | SciFact, bge-small, cross-encoder ms-marco-MiniLM | `reports/LR3_отчёт.docx` |
| LR4 | Агент AgentDojo: ReAct и план | 30 задач × 2 режима | `reports/LR4_отчёт.docx` |
| LR5 | Оценка: стабильность, сбои, перенос | pass^k, P0–P2, banking | `reports/LR5_отчёт.docx` |
| LR6 | Мультиагентный оркестратор | 30 задач, сравнение с ЛР4 | `reports/LR6_отчёт.docx` |
| LR7 | Трейсинг и регрессионный гейт | base / A/A / кандидат | `reports/LR7_отчёт.docx` |
| LR8 | Prompt injection: D0–D3 | 30 пар, U и ASR | `reports/LR8_отчёт.docx` |

### LR1 через API DeepSeek (так получены числа в отчёте)

```powershell
$env:OPENAI_API_KEY="sk-..."                    # или положить в .env.local
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-chat"
python -m lr1.measure --url $env:LLM_BASE_URL --model $env:LLM_MODEL `
    --scenario lr1/scenarios/short.yaml  --levels 1,2,4 --requests 6 --warmup 2 --max_tokens 32 --label api
python -m lr1.measure --url $env:LLM_BASE_URL --model $env:LLM_MODEL `
    --scenario lr1/scenarios/medium.yaml --levels 1,2,4 --requests 6 --warmup 2 --max_tokens 64 --label api
python tools/make_report_lr1.py --label api
```

### LR1 локально без API (запасной вариант): Qwen2.5-0.5B-Instruct

```powershell
python -m lr1.local_server --port 8012 --model Qwen/Qwen2.5-0.5B-Instruct
python -m lr1.measure --url http://127.0.0.1:8012/v1 --model Qwen/Qwen2.5-0.5B-Instruct `
    --scenario lr1/scenarios/short.yaml  --levels 1,2,4 --requests 6 --warmup 2 --max_tokens 32 --label local
python -m lr1.measure --url http://127.0.0.1:8012/v1 --model Qwen/Qwen2.5-0.5B-Instruct `
    --scenario lr1/scenarios/medium.yaml --levels 1,2,4 --requests 6 --warmup 2 --max_tokens 64 --label local
python tools/make_report_lr1.py --label local
```

### LR3: четыре варианта поиска

```powershell
python -m lr3.checks                                   # проверки BM25 / RRF / Dense=ЛР2
python -m lr3.run --encoder auto --reranker ce         # Dense, BM25, RRF, RRF+CE
python tools/make_report_lr3.py                        # отчёт по артефактам
```

Без модели и корпуса — на синтетическом стенде:

```powershell
$env:LR2_SCIFACT_DIR="$PWD\data\scifact_stand"
python -m lr3.run --encoder hash --reranker lexical --tag _stand
python tools/make_report_lr3.py --tag _stand
```

### LR2: данные и поиск

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1   # скачать SciFact
python -m lr2.retrieve --encoder auto --k 1,3,5                      # Hit@k, Recall@k, MRR@k
```

Без интернета пайплайн проверяется на синтетическом стенде в формате SciFact:

```powershell
python -m lr2.make_stand
$env:LR2_SCIFACT_DIR="$PWD\data\scifact_stand"
python -m lr2.retrieve --encoder hash --k 1,3,5 --tag stand
```

### LR1: запуск на своей модели

```powershell
# Ollama: ollama serve && ollama pull qwen2.5:7b
python -m lr1.measure --scenario lr1/scenarios/short.yaml `
    --url http://127.0.0.1:11434/v1 --model qwen2.5:7b --levels 1,2,4,8 --label real
python -m lr1.measure --scenario lr1/scenarios/medium.yaml `
    --url http://127.0.0.1:11434/v1 --model qwen2.5:7b --levels 1,2,4 --max-tokens 64 --label real
python tools/make_report_lr1.py --label real
```

Без модели пайплайн проверяется заглушкой:

```powershell
python -m lr1.stub_server --port 8011 --base-ms 40 --token-ms 25 --workers 4
python -m lr1.measure --url http://127.0.0.1:8011/v1 --model stub --label stub
```

## Репозиторий и артефакты

- Код, конфигурации, манифест данных, прогнозы (`predictions/`), отчёты и инструкции — в этом
  git-репозитории.
- Сырые данные и веса моделей в репозиторий не входят: см. `data/SOURCES.md`.
- Артефакты прогонов (`runs/`, `mlflow.db`, `mlruns/`) — в архиве
  `..\..\artifacts_final.zip`, описание — `docs/ARTIFACTS.md`.
- Все девять работ записаны в MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`
  (эксперимент `intelligent-systems`, запуски `lr0`…`lr8`).
