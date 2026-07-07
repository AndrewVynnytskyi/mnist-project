# ============================================================
#  MNIST Project — Multi-stage Dockerfile
# ============================================================
# Stage 1: builder  — install dependencies into a venv
# Stage 2: runtime  — copy only the venv + source code
#
# Multi-stage keeps the final image lean (~500 MB vs ~1.5 GB).
# ============================================================

# ---------- Stage 1: builder --------------------------------
FROM python:3.11-slim AS builder

# System build deps (needed by some wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy dependency manifest first — Docker layer-caches this step
# unless pyproject.toml changes, so re-builds are fast.
COPY pyproject.toml ./

# Create isolated virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip then install project dependencies (CPU-only torch for CI/inference)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.3.0+cpu \
        torchvision==0.18.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir ".[dev]"


# ---------- Stage 2: runtime --------------------------------
FROM python:3.11-slim AS runtime

# Non-root user for security best practice
RUN useradd --create-home appuser

# Copy the virtual environment from the builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Copy source code (respects .dockerignore — data/ and outputs/ are excluded)
COPY --chown=appuser:appuser . .

# Pre-create the data directory so MNIST can download here
RUN mkdir -p /app/data /app/outputs && chown -R appuser:appuser /app

USER appuser

# Expose W&B environment variable (pass your key with -e WANDB_API_KEY=...)
ENV WANDB_API_KEY=""
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app/src"

# Default: run training with the bundled config.
# Override with: docker run <image> python src/experiments/adversarial_fgsm.py ...
CMD ["python", "src/train.py"]
