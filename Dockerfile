FROM python:3.11-slim

WORKDIR /app

# Install minimal runtime libs for RapidOCR / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config ./config
COPY src ./src
COPY scripts ./scripts

ENV PYTHONUNBUFFERED=1
EXPOSE 8765

# Default runs in FastAPI Hub mode; set PILOT_OPENAI_URL + OPENAI_API_KEY for cloud VLM fallback,
# or --profile l0_only for pure zero-token deterministic rules.
CMD ["python", "scripts/run_hub.py", "--host", "0.0.0.0", "--port", "8765", "--profile", "fast_moe"]
