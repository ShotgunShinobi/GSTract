# Runtime image for the API and workers. The synthetic generator (Chromium) is a dev-time tool
# and is not included; build datasets on a dev machine or in CI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GSTRACT_HOME=/srv \
    OMP_THREAD_LIMIT=1 GSTRACT_VAR_DIR=/srv/var GSTRACT_RUNS_DIR=/srv/runs GSTRACT_DATA_DIR=/srv/data

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-tam libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 gstract
WORKDIR /srv
COPY pyproject.toml README.md ./
COPY gstract ./gstract
RUN pip install '.[postgres,otel,ml]'
COPY web ./web
COPY datasets ./datasets
RUN mkdir -p /srv/var /srv/runs /srv/data && chown -R gstract:gstract /srv
USER gstract

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/healthz').status != 200)"
CMD ["uvicorn", "gstract.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
