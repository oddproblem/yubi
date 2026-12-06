.PHONY: run test build

# Single-command execution path required by the brief: builds the
# container and runs the full test + valuation pipeline end-to-end on
# sample evaluation data in well under 3 minutes.
run:
	docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation

test:
	python3 -m pytest tests/ -v

build:
	docker build -t yubi-illiquid-valuation .
