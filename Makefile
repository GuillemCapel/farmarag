.PHONY: install dev ingest index serve ask eval eval-full test lint format docker clean

PY ?= python

install:            ## Install with the ONNX models extra
	$(PY) -m pip install -e ".[models]"

dev:                ## Install with dev tools
	$(PY) -m pip install -e ".[dev,models]"

ingest:             ## Download the drug labels from AEMPS CIMA
	farmarag ingest

index:              ## Build the hybrid index
	farmarag index

serve:              ## Web UI + API on http://127.0.0.1:8000
	farmarag serve

eval:               ## Retrieval ablation + scope guard (fast, no LLM)
	farmarag eval

eval-full:          ## ... plus end-to-end answers with the configured LLM
	farmarag eval --generation

test:
	$(PY) -m pytest --cov=farmarag --cov-report=term-missing

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests
	ruff check --fix src tests

docker:             ## Full stack (app + Ollama)
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist build
