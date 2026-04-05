FROM nvcr.io/nvidia/pytorch:24.03-py3

LABEL maintainer="trail-nlp"
LABEL description="TRAIL: Trust-Aware Cross-Lingual Alignment for Reliable LLMs"
LABEL version="1.0.0"

WORKDIR /workspace/trail

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files first for layer caching
COPY requirements.txt requirements-dev.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the full project
COPY . .

# Install the package in editable mode
RUN pip install --no-cache-dir -e .

# Smoke-test the installation
RUN python -c "from trail import TrailLoss, TrustIndex, TrustGatedPredictor; \
               print(f'TRAIL v{__import__(\"trail\").__version__} installed OK')"

# Create output directories
RUN mkdir -p outputs/checkpoints outputs/logs outputs/results data/raw data/processed

# Default: run unit tests
CMD ["python", "-m", "pytest", "tests/unit/", "-v", "--tb=short", "-m", "not gpu"]
