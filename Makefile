.PHONY: install test lint dashboard

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

dashboard:
	python scripts/dashboard.py
