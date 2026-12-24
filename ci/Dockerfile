FROM pytorch/pytorch:2.16.0-cuda13.5-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends g++ git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir absl-py opt-einsum "numpy>=2.3.4" ruff --break-system-packages
