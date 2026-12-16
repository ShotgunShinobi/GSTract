# Common tasks. `make help` lists them.
VENV ?= .venv
GSTRACT ?= $(VENV)/bin/gstract
WORKERS ?= 4
POLICIES ?= offline,offline-ml

.PHONY: help install data smoke-data test lint eval eval-full report gate baseline serve worker up down

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## venv + all extras + Chromium for the generator (needs uv; tesseract with hin and tam)
	uv venv --python 3.12 $(VENV)
	uv pip install -p $(VENV) -e '.[generator,postgres,otel,dev,ml]'
	$(VENV)/bin/python -m playwright install chromium

data: ## generate every synthetic split (dev, test, adversarial, smoke)
	$(GSTRACT) generate --split all --workers $(WORKERS)

smoke-data: ## rebuild only the 50 smoke documents from the frozen manifest (what CI does)
	$(GSTRACT) materialize smoke --workers $(WORKERS)

test: ## unit and integration tests
	OMP_THREAD_LIMIT=1 $(VENV)/bin/pytest -q

lint: ## ruff
	$(VENV)/bin/ruff check gstract tests

eval: ## smoke eval of $(POLICIES) with an HTML report
	$(GSTRACT) eval --datasets smoke --policies $(POLICIES) --workers $(WORKERS) --report

eval-full: ## every split for $(POLICIES) with an HTML report
	$(GSTRACT) eval --datasets smoke,adversarial,dev,test --policies $(POLICIES) --workers $(WORKERS) --report

report: ## re-render the latest run's report (RUNS=id1,id2 to compare runs)
	$(GSTRACT) report $(if $(RUNS),--runs $(RUNS))

gate: ## CI gate: latest run vs datasets/baselines/smoke.json
	$(GSTRACT) gate

baseline: ## make the latest run the smoke baseline (commit the file afterwards)
	$(GSTRACT) gate --write-baseline

serve: ## API + UI on http://localhost:8000; without REDIS_URL jobs run in-process
	$(VENV)/bin/uvicorn gstract.api.app:app --reload --port 8000

worker: ## RQ worker (needs REDIS_URL)
	$(GSTRACT) worker

up: ## docker compose stack (UI on :8080, API on :8000)
	docker compose up --build -d

down: ## stop the stack
	docker compose down
