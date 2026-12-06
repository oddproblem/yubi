FROM python:3.13.18-slim

WORKDIR /app

# Strict dependency pinning -- build fails if versions drift.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY tests/ tests/

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

# Web UI port, used by `python -m src.web --host 0.0.0.0` (see `make docker-serve`).
EXPOSE 8000

# One-command execution: runs the test suite (empirical proof of
# invariants) then the end-to-end valuation pipeline on sample data.
CMD ["sh", "-c", "python -m pytest tests/ -q -p no:cacheprovider && python -m src.cli --quiet-warnings"]
