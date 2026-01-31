FROM python:3.9-slim

WORKDIR /app

# Install curl for healthcheck
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies (CPU-only torch to save space/time)
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY src/ src/
COPY model/ model/
RUN mkdir -p results

# Default command
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port $API_PORT"]
