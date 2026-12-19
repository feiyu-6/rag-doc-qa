# 默认只启动 API；UI 由 docker-compose 用 streamlit 命令覆盖启动
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY ui ./ui
COPY eval ./eval
COPY data/sample_docs ./data/sample_docs

RUN mkdir -p /app/data/uploads /app/data/chroma

EXPOSE 8000 8501

CMD ["uvicorn", "rag_doc_qa.api:app", "--host", "0.0.0.0", "--port", "8000"]
