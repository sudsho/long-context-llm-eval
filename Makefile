.PHONY: install test lint smoke run run-offline dashboard docker

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest tests -q

lint:
	ruff check src tests

# offline: no API keys, no network, no model download (mock reader)
smoke:
	python scripts/smoke.py

run-offline:
	python -m src.suite suites/needle_offline_mock.yaml

run:
	python -m src.suite suites/needle_32k.yaml

dashboard:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

docker:
	docker build -t long-context-llm-eval .
