.PHONY: run test build valuate serve bench bench-quick docker-serve

# Override on systems without python3 on PATH, e.g. `make test PYTHON=python`.
PYTHON ?= python3
IMAGE  ?= yubi-illiquid-valuation
PORT   ?= 8000

# Single-command execution path required by the brief: builds the
# container and runs the full test + valuation pipeline end-to-end on
# sample evaluation data in well under 3 minutes.
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

test:
	$(PYTHON) -m pytest tests/ -v

valuate:
	$(PYTHON) -m src.cli

# Web UI on http://127.0.0.1:$(PORT)
serve:
	$(PYTHON) -m src.web --port $(PORT)

docker-serve: build
	docker run --rm -p $(PORT):8000 $(IMAGE) python -m src.web --host 0.0.0.0 --port 8000

bench:
	$(PYTHON) -m src.bench

bench-quick:
	$(PYTHON) -m src.bench --quick
