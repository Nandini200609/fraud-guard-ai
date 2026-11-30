# =========================================================================
# FraudGuard AI - Production Unified Multi-Stage Dockerfile
# Serves React SPA + FastAPI REST Endpoints + LightGBM Inference on one port
# =========================================================================

# Stage 1: Build Frontend (React + Vite + TypeScript)
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend

# Copy package definitions and install exact dependencies
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

# Copy frontend source files
COPY frontend/ ./

# Build frontend with relative API paths (unified domain)
ENV VITE_API_BASE_URL=""
ENV VITE_DEMO_MODE="false"
RUN npm run build

# Stage 2: Python Runtime (FastAPI + LightGBM Inference Engine)
FROM python:3.12-slim AS runtime
WORKDIR /app

# Install OpenMP runtime required by LightGBM binary booster
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY src/ ./src/

# Copy model artifacts and metadata (5.2 MB total)
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/


# Copy compiled frontend distribution from builder stage
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Ensure runtime directories exist
RUN mkdir -p /app/logs

# Set production environment defaults
ENV PYTHONUNBUFFERED=1
ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

# Launch unified application on cloud-assigned PORT
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
