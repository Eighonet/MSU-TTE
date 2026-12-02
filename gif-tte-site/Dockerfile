FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIF_ASSETS_DIR=/data \
    NUMBA_CACHE_DIR=/tmp/numba-cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 gif

COPY application/requirements*.txt ./application/
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu' \
    && python -m pip install --no-cache-dir -r application/requirements-gif.txt \
        'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu' 'waitress>=3,<4' \
    && python -m pip check

COPY application/ ./application/

USER gif
EXPOSE 5100
CMD ["waitress-serve", "--listen=0.0.0.0:5100", "--call", "application.app:create_app"]
