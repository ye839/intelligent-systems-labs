# Демонстрация LR0–LR3 одной командой.
#   powershell -ExecutionPolicy Bypass -File run_demo.ps1
# Скрипт использует окружение проекта (.venv) и печатает, что запускает.

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $root

function Step($title, $cmd) {
    Write-Host ""
    Write-Host ("=== " + $title + " ===") -ForegroundColor Cyan
    Write-Host ("> " + $cmd) -ForegroundColor DarkGray
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { Write-Host "ШАГ ЗАВЕРШИЛСЯ С ОШИБКОЙ: $title" -ForegroundColor Red }
}

# ---------- LR0 ----------
Step "LR0: проверки"            "& '$py' -m lr0.checks"
Step "LR0: эксперимент 1"       "& '$py' -m lr0.experiments seeds"
Step "LR0: эксперимент 2"       "& '$py' -m lr0.experiments search --trials 40"
Step "LR0: эксперимент 3"       "& '$py' -m lr0.experiments final"
Step "LR0: отчёт"               "& '$py' tools\make_report.py lr0"

# ---------- LR1 ----------
Step "LR1: замеры на локальной заглушке" "& '$py' -m lr1.measure --url http://127.0.0.1:8011/v1 --model stub --label stub --levels 1,2,4 --requests 6"
Step "LR1: отчёт"                        "& '$py' tools\make_report_lr1.py --label stub"

# ---------- LR2 ----------
Step "LR2: поиск"        "& '$py' -m lr2.retrieve --encoder hash --k 1,3,5"
Step "LR2: отчёт"        "& '$py' tools\make_report_lr2.py"

# ---------- LR3 ----------
Step "LR3: проверки"     "& '$py' -m lr3.checks"
Step "LR3: четыре варианта" "& '$py' -m lr3.run --encoder hash --reranker lexical"
Step "LR3: отчёт"        "& '$py' tools\make_report_lr3.py"

Write-Host ""
Write-Host "Готово. Отчёты: reports\LR0_отчёт.docx ... LR3_отчёт.docx" -ForegroundColor Green
