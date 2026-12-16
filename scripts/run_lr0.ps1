# Запуск LR0 на машине с PyTorch (итоговая серия)

python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
python -m lr0.train --config lr0/configs/base.yaml
python -m lr0.checks
python -m lr0.experiments seeds
python -m lr0.experiments search --trials 40
python -m lr0.experiments final
python tools/make_report.py lr0
