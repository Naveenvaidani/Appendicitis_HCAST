FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/preprocessing/ ./src/preprocessing/
COPY src/models/ ./src/models/
COPY src/inference/ ./src/inference/
COPY product_deployment/ ./product_deployment/

EXPOSE 8000

CMD ["uvicorn", "product_deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
