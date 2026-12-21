# Multi-stage CUDA 12.6 builder + runtime image for hg4-engine

FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile pyproject.toml ./
COPY csrc ./csrc
COPY python ./python
COPY bench ./bench

RUN make cuda v2-cuda


FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

LABEL org.opencontainers.image.title="hg4-engine" \
      org.opencontainers.image.description="Native C11 + CUDA Hadamard-Grouped (HG4-16R) inference engine with continuous batching and OpenAI-compatible SSE server" \
      org.opencontainers.image.source="https://github.com/santhoshsathish94/hg4-engine" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HG4_LIB_DIR=/app/bin \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev libgomp1 python3 python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/build/*.so /app/bin/
COPY pyproject.toml README.md ./
COPY python ./python
COPY bench ./bench

RUN python3 -m pip install --break-system-packages --no-cache-dir . hf_transfer

EXPOSE 8080
ENTRYPOINT ["hg4"]
CMD ["info"]
