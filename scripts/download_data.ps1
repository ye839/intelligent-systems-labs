# Скачивание данных SciFact (официальный tarball AllenAI)
# Запускать на машине с интернетом: powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$data = Join-Path $root "data"
$target = Join-Path $data "scifact"
$tar = Join-Path $env:TEMP "scifact.tar.gz"
$tmp = Join-Path $env:TEMP "scifact_extract"

New-Item -ItemType Directory -Force -Path $data, $target | Out-Null
if (Test-Path $tar) { Remove-Item $tar -Force }

Write-Host "Скачиваю SciFact (~10 МБ)..."
curl.exe -L --fail "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz" -o $tar
if (-not (Test-Path $tar)) { throw "не удалось скачать архив" }

Write-Host "Распаковываю..."
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
tar.exe -xzf $tar -C $tmp

$corpus = Get-ChildItem $tmp -Recurse -Filter "corpus.jsonl" | Select-Object -First 1
$claims = Get-ChildItem $tmp -Recurse -Filter "claims_dev.jsonl" | Select-Object -First 1
if (-not $corpus -or -not $claims) { throw "в архиве не найдены corpus.jsonl / claims_dev.jsonl" }

Copy-Item $corpus.FullName (Join-Path $target "corpus.jsonl") -Force
Copy-Item $claims.FullName (Join-Path $target "claims_dev.jsonl") -Force

Write-Host ("Готово: {0} документов, {1} утверждений" -f `
    (Get-Content (Join-Path $target "corpus.jsonl") | Measure-Object -Line).Lines, `
    (Get-Content (Join-Path $target "claims_dev.jsonl") | Measure-Object -Line).Lines)
Write-Host "Дальше: python -m lr2.retrieve --encoder auto --k 1,3,5"
