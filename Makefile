PYTHON ?= python3
IMAGE  ?= yubi-p4

.PHONY: run run-local test coverage install bench

install:
	$(PYTHON) -m pip install -r requirements.txt

# One command: build the container and run the full audit end-to-end
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# Same thing without Docker (for fast local development)
run-local:
	$(PYTHON) -m src.main

test:
	$(PYTHON) -m pytest -q

# Tests plus a coverage report; fails if coverage drops below 95%
coverage:
	$(PYTHON) -m pytest -q --cov=src --cov-report=term-missing --cov-fail-under=95

# Lean benchmark: 1,000 calls, 120 s timeout. Larger runs are opt-in: make bench ARGS="--calls 20000"
bench:
	$(PYTHON) -m src.benchmark $(ARGS)
