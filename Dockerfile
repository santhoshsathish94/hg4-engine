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


FROM nvidia/cuda:12.6.3-base-ubuntu24.04

LABEL org.opencontainers.image.title="hg4-engine" \
      org.opencontainers.image.description="Native C11 + CUDA Hadamard-Grouped (HG4-16R) inference engine with continuous batching and OpenAI-compatible SSE server" \
      org.opencontainers.image.source="https://github.com/santhoshsathish94/hg4-engine" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HG4_LIB_DIR=/app/bin \
    HF_HUB_ENABLE_HF_TRANSFER=1

# Only runtime libs needed (verified via ldd: zero cublas/cudnn/cufft/cusparse/curand/npp/nvrtc/gcc!)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 python3 python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy ONLY libcudart.so.12.* (~700 KB) from builder — cuts ~2 GB of unused CUDA libs!
COPY --from=builder /usr/local/cuda-12.6/targets/x86_64-linux/lib/libcudart.so.12.* /usr/local/lib/
RUN ldconfig

# Install Python runtime deps BEFORE copying repo code so code updates only pull ~10 MB!
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        "numpy>=1.24" "huggingface_hub>=0.23" "safetensors>=0.4" \
        "tokenizers>=0.19" "tiktoken>=0.7" "requests>=2.31" hf_transfer

WORKDIR /app
COPY --from=builder /src/build/*.so /app/bin/
COPY pyproject.toml README.md ./
COPY python ./python
COPY bench ./bench

RUN python3 -m pip install --break-system-packages --no-cache-dir --no-deps . \
    && test "$(ls -1 /app/bin/*.so | wc -l)" -eq 5 \
    && ldd_out="$(ldd /app/bin/*.so)" \
    && ! printf '%s\n' "$ldd_out" | grep -q "not found" \
    && python3 -c "import ctypes, glob; [ctypes.CDLL(p) for p in sorted(glob.glob('/app/bin/*.so'))]; print('ALL_5_SO_CDLL_OK')" \
    && hg4 info

EXPOSE 8080
ENTRYPOINT ["hg4"]
CMD ["info"]
