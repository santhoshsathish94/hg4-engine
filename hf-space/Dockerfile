FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    HG4_PACKER_LIB=/app/libhg4_fast_packer.so

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY csrc/hg4_fast_packer.c /tmp/hg4_fast_packer.c
RUN gcc -O3 -fopenmp -ffp-contract=off -shared -fPIC \
        /tmp/hg4_fast_packer.c -o /app/libhg4_fast_packer.so -lm \
    && rm -f /tmp/hg4_fast_packer.c

COPY hf-space/requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt

COPY hf-space/app.py /app/app.py

EXPOSE 7860
CMD ["python3", "/app/app.py"]
