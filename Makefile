.PHONY: install train test run docker-build docker-up docker-down clean

PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt -r requirements-dev.txt

train:
	$(BIN)/python -m scripts.train

test:
	$(BIN)/pytest

run:
	$(BIN)/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t iris-logistic-api:1.0.0 .

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
