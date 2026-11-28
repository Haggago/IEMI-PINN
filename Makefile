.PHONY: install data train sensitivity test

install:
	python3 -m venv .venv
	.venv/bin/pip install -e .

data:
	PYTHONPATH=src .venv/bin/python scripts/generate_data.py

train:
	PYTHONPATH=src .venv/bin/python scripts/train.py

evaluate:
	PYTHONPATH=src .venv/bin/python scripts/evaluate.py

sensitivity:
	PYTHONPATH=src .venv/bin/python scripts/sensitivity.py

test:
	PYTHONPATH=src .venv/bin/python -m pytest
