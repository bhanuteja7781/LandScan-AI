FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal-dev \
    gdal-bin \
    libgl1 \
    libglib2.0-0 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lean
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Non-root user 1000 required by Hugging Face Spaces
RUN useradd -m -u 1000 user
COPY --chown=user:user . /app

USER user
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
