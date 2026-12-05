PYTHON ?= python3
IMAGE  ?= yubi-p4

.PHONY: run run-local test coverage install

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
