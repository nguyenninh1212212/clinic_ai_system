# syntax=docker/dockerfile:1

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv/app


# Tesseract is used for OCR; libgomp is required by some numerical/ML libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Keep the heavier local inference packages out of the default API image.
ARG INSTALL_ML_PACKAGES=false
COPY requirements.txt requirements-ml.txt ./
RUN if [ "$INSTALL_ML_PACKAGES" = "true" ]; then \
        pip install -r requirements-ml.txt; \
    else \
        pip install -r requirements.txt; \
    fi

COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./alembic.ini
COPY scripts ./scripts

# The API and worker both write uploaded files to this mounted directory.
RUN groupadd --system app \
    && useradd --system --gid app --create-home --home-dir /home/app app \
    && mkdir -p /srv/app/data/uploads \
    && chown -R app:app /srv/app

USER app

EXPOSE 8000

# Compose can override this for the worker and migration containers.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]