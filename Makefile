.PHONY: install test lint run dashboard docker

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest tests -q

lint:
	ruff check src tests

run:
	python -m src.suite suites/needle_32k.yaml

dashboard:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

docker:
	docker build -t long-context-llm-eval .
