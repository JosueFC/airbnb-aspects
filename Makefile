.PHONY: test lint fmt

test:
	python -m pytest

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff check --fix .
	ruff format .
