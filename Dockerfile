# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=12.6.3
ARG UBUNTU_VERSION=24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}

ARG SVT_AV1_VERSION=2.3.0
ARG SVT_AV1_SHA256=cb5332146a5b407b79c254279053ebbe21c0cabe2141c469e45da1a9f0e6d924
ARG WEIGHTS_RELEASE_TAG=weights-v1
ARG WEIGHTS_ASSET=weights.pth
ARG WEIGHTS_SHA256=25d49a0128b1ecf218d8717b8a4041748b7fde25d8defb4ce82e53f120de9804
ARG WEIGHTS_BASE_URL=https://github.com/erat-verbum/enhancia-realviformer/releases/download

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app \
    WORKER_INPUT_DIR=/input \
    WORKER_OUTPUT_DIR=/output \
    WORKER_STATE_DIR=/state \
    REALVIFORMER_CACHE_DIR=/state/cache \
    REALVIFORMER_WEIGHTS=/app/weights/weights.pth

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        ffmpeg \
        mkvtoolnix \
        nasm \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04's svt-av1 package (1.7.0) predates the required --fgs-table and
# --enable-variance-boost flags, so build SvtAv1EncApp from pinned upstream source.
RUN set -eux; \
    curl -fsSL --retry 3 \
        "https://github.com/AOMediaCodec/SVT-AV1/archive/refs/tags/v${SVT_AV1_VERSION}.tar.gz" \
        -o /tmp/svt-av1.tar.gz; \
    echo "${SVT_AV1_SHA256}  /tmp/svt-av1.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/svt-av1-src; \
    tar -xzf /tmp/svt-av1.tar.gz -C /tmp/svt-av1-src --strip-components=1; \
    cmake -S /tmp/svt-av1-src -B /tmp/svt-av1-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_TESTING=OFF \
        -DREPRODUCIBLE_BUILDS=ON \
        -DCMAKE_OUTPUT_DIRECTORY=/tmp/svt-av1-build/bin; \
    cmake --build /tmp/svt-av1-build --target SvtAv1EncApp -j"$(nproc)"; \
    install -m 0755 /tmp/svt-av1-build/bin/SvtAv1EncApp /usr/local/bin/SvtAv1EncApp; \
    test -x /usr/local/bin/SvtAv1EncApp; \
    rm -rf /tmp/svt-av1.tar.gz /tmp/svt-av1-src /tmp/svt-av1-build; \
    apt-get purge -y cmake nasm; \
    apt-get autoremove -y; \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip==25.1.1

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY archs /app/archs
COPY enhancia_realviformer /app/enhancia_realviformer
COPY grain_presets /app/grain_presets
COPY dvd_upscale.py /app/dvd_upscale.py
COPY LICENSE /app/LICENSE

RUN mkdir -p /app/weights /input /output /state/cache \
    && curl -fsSL --retry 3 \
        "${WEIGHTS_BASE_URL}/${WEIGHTS_RELEASE_TAG}/${WEIGHTS_ASSET}" \
        -o /app/weights/weights.pth \
    && echo "${WEIGHTS_SHA256}  /app/weights/weights.pth" | sha256sum -c -

RUN printf '#!/bin/sh\nexec python3 -m enhancia_realviformer "$@"\n' \
        > /usr/local/bin/enhancia-realviformer \
    && chmod +x /usr/local/bin/enhancia-realviformer

VOLUME ["/state"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read()"

STOPSIGNAL SIGTERM
CMD ["python3", "-m", "enhancia_realviformer", "serve"]
