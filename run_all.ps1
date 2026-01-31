$env:PYTHONPATH="."
python src/preprocess.py
if ($?) { python -m src.train }
if ($?) { python -m src.evaluate }
