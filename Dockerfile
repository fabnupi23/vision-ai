# syntax=docker/dockerfile:1
# Two images from one file:
#
#   --target serve    the API and the Streamlit UI: OpenCV + ONNX Runtime, no PyTorch
#   --target trainer  the one-shot training job: adds CPU PyTorch, torchvision and ONNX export
#
# Keeping PyTorch out of the serving image is the point of exporting to ONNX: the image is
# much smaller and has fewer dependencies to patch.

# --------------------------------------------------------------------- build stages
FROM python:3.12-slim AS build-serve
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[api,ui]"

FROM python:3.12-slim AS build-train
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# Torch first, from the CPU index, so the project install below reuses it.
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.2
RUN pip install --upgrade pip \
    && pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
       --index-url https://download.pytorch.org/whl/cpu
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[train]"

# ------------------------------------------------------------------- runtime base
FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/fabnupi23/vision-ai" \
      org.opencontainers.image.licenses="MIT"
RUN groupadd --system --gid 10001 visionai \
    && useradd --system --uid 10001 --gid visionai --create-home --home-dir /home/visionai visionai
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VISIONAI_DATA_DIR=/app/data \
    VISIONAI_RUNS_DIR=/app/runs \
    VISIONAI_MODELS_DIR=/app/models \
    TORCH_HOME=/app/data/torch
WORKDIR /app
RUN mkdir -p data runs models && chown -R visionai:visionai /app

# ---------------------------------------------------------------------- targets
FROM runtime AS trainer
LABEL org.opencontainers.image.title="vision-ai-trainer"
COPY --from=build-train /opt/venv /opt/venv
COPY --chmod=0755 scripts/train.sh /usr/local/bin/visionai-train
USER visionai
CMD ["visionai-train"]

FROM runtime AS serve
LABEL org.opencontainers.image.title="vision-ai"
COPY --from=build-serve /opt/venv /opt/venv
USER visionai
EXPOSE 8000 8501
CMD ["visionai", "serve", "--host", "0.0.0.0", "--port", "8000"]
