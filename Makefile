PYTHON ?= python3
IMAGE  ?= yubi-p4

.PHONY: run test docker-run install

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
