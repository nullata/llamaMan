FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
# Some index pages are large (sqlalchemy's is several MB); on a slow link the
# default 15s timeout fails them and pip reports "from versions: none".
RUN pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt

COPY . .

VOLUME ["/models", "/data", "/tmp/llama-logs"]

EXPOSE 5000
EXPOSE 42069
EXPOSE 8000-8020

# No ENV defaults: config.py has them, and an ENV here would look like a
# setting the user chose (it would stop LLAMA_NETWORK being detected, and
# show runtime settings as coming from the environment).

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -f http://localhost:5000/health || exit 1

ENTRYPOINT []
CMD ["gunicorn", "-c", "gunicorn.conf.py", "app:app"]
