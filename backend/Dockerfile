FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Exercise Kombu's Redis version check without contacting a broker.
RUN python - <<'PY'
from types import SimpleNamespace
import celery, kombu, redis
from kombu.transport.redis import Channel

print("Celery", celery.__version__, "Kombu", kombu.__version__, "redis-py", redis.__version__)
Channel._get_client(SimpleNamespace(global_keyprefix=""))
PY

COPY . .

EXPOSE 8000

CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
