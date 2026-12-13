PYTHON ?= python
TICKER ?= QQQ

.PHONY: train run test lint up down

train:
	$(PYTHON) -m ml_pipeline.train --ticker $(TICKER)

run:
	uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

lint:
	ruff check ml_pipeline backend tests

test: lint
	pytest -v

up:
	docker compose up --build -d

down:
	docker compose down
