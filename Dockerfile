FROM python:3.11-slim

# Prevent .pyc clutter and ensure logs stream immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies first (cached Docker layer for faster rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only application code (secrets & data excluded via .dockerignore)
COPY backend ./backend
COPY frontend ./frontend

# Ensure runtime storage folders exist
RUN mkdir -p data/uploads data/faiss_index

EXPOSE 8000

# Single worker keeps local FAISS/manifest file writes safe; honors cloud $PORT
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
