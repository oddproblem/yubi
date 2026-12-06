FROM python:3.13.18-slim

WORKDIR /app

# Strict dependency pinning -- build fails if versions drift.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/

# One-command execution: runs the test suite (empirical proof of
# invariants) then the end-to-end valuation pipeline on sample data.
CMD ["sh", "-c", "python -m pytest tests/ -q && python -m src.cli"]
