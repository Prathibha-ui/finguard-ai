FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements-phase2.txt .
RUN pip install --no-cache-dir -r requirements-phase2.txt

COPY src ./src
COPY services ./services
COPY scripts ./scripts

EXPOSE 8000 8501
