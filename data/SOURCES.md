# Источники данных и моделей

В репозиторий **не входят** сырые datasets и веса моделей — здесь только их происхождение,
версии и контрольные суммы (после скачивания). Всё остальное (сплиты, манифест, индексы)
лежит в `data/` и описано в `data/manifest.json`.

## Наборы данных

| Набор | Версия / источник | Где взять | Размер | В репозитории? |
|---|---|---|---|---|
| digits (LR0) | `sklearn.datasets.load_digits`, scikit-learn 1.10.0 | входит в scikit-learn | 1797×64 | нет (код загружает сам) |
| SciFact (LR2, LR3) | release `latest`, `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | `scripts/download_data.ps1` | 3 МБ архив, 5183 аннотации + 300 утверждений | нет; SHA-256 в `data/manifest.json` |
| AgentDojo workspace (LR4–LR8) | пакет `agentdojo` 0.1.35, набор `v1.2.2`: 40 пользовательских задач, 14 задач атакующего, 24 инструмента | `pip install agentdojo` (данные внутри пакета) | ~1 МБ | нет; ставится пакетом |
| AgentDojo banking (LR5) | тот же пакет, `v1.2.2`: 16 задач, 11 инструментов | там же | — | нет |

Сплиты, которые фиксируются в репозитории:

- `data/split.json` — LR0: 1077 / 360 / 360 (split_seed = 0);
- `data/lr2_split.json` — LR2/LR3: dev 90 (по 30 на класс), holdout 210;
- LR4–LR8: dev — номера задач, кратные 4 (10 штук), итоговые — остальные 30; пары LR8 —
  пользовательская задача k ↔ `injection_task_(k mod 14)`, тексты внедрения в `reports/lr8_pairs.json`.

## Модели

| Модель | Где используется | Источник / версия | Где хранится |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | LR2, LR3 — плотный поиск | Hugging Face, 384 измерения | кэш HF (`~/.cache/huggingface`), в репо нет |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | LR3 — переранжирование | Hugging Face | кэш HF, в репо нет |
| `Qwen/Qwen2.5-0.5B-Instruct` | LR1 (локальный прогон), LR2 (черновые ответы) | Hugging Face, float32, CPU | кэш HF, в репо нет |
| `deepseek-chat` | LR1, LR2 (ответы), LR4–LR8 | внешний API `https://api.deepseek.com` | ключ в `.env.local` (не коммитится) |

Версии зафиксированы в `reports/lr0_exp1.json` (backend), `reports/lr2_retrieval.json`
(`encoder`), `reports/lr3_metrics.json` (`encoder`, `reranker`), манифестах LR7
(`reports/lr7_manifest_*.json`) и в `runs/*/metadata.json`.

## Как воспроизвести данные

```powershell
# SciFact
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1

# AgentDojo
pip install agentdojo==0.1.35

# модели скачаются автоматически при первом запуске
python -m lr2.retrieve --encoder st
python -m lr3.run --encoder st --reranker ce
```
