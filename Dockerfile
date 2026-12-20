# syntax=docker/dockerfile:1
# OrderIQ serving image (spec E v3, REQ-E-15; no chromadb, REQ-E-26). Build: docker build -t orderiq .
# Run: docker run --rm -p 8000:8000 -e PSEUDONYM_KEY=<random hex> orderiq
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv \
    PREDICTION_LOG_PATH=/srv/logs/predictions.jsonl \
    USE_LLM_STUB=1

WORKDIR /srv
COPY requirements-serve.txt .
# Optional build secret 'pip_ca': a CA bundle for builds behind a TLS-inspecting proxy. It is mounted only
# for this step and never stored in the image.
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install --no-cache-dir -r requirements-serve.txt

COPY app/ app/
COPY src/ src/
COPY mlops/ mlops/
COPY guardrails/ guardrails/
COPY dashboard/ dashboard/
COPY prompts/ prompts/
COPY models/ models/
COPY data/restaurants.csv data/help_center.json data/golden_set.json data/oos_questions.json data/

RUN useradd --create-home --uid 10001 orderiq && mkdir -p /srv/logs && chown orderiq /srv/logs
USER orderiq

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
