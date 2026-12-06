# Reproducible runtime: base image pinned by digest, every dependency pinned by hash.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home runner && chown -R runner /app
USER runner

# default: full end-to-end run (7 stress scenarios -> CSV -> valuation -> scoring vs truth)
ENTRYPOINT ["python", "-m", "yubival"]
CMD ["demo", "--out", "reports"]
