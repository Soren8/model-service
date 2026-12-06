# syntax=docker/dockerfile:1.7

# Optional engines, "on" or "off". An engine that is off is not built and its
# directory under /opt/engines/ is empty.
ARG ENGINE_LLAMACPP_SENSENOVA_LOOP=off
ARG ENGINE_LIGHTLLM_SENSENOVA_LOOP=off
ARG ENGINE_TENSORFOLD=off

# SenseNova Loop is not in a llama.cpp release yet. This engine builds the
# upstream pull request (ggml-org/llama.cpp#32588) at a pinned commit.
# The CUDA backend calls the driver library (libcuda.so.1), which exists only at
# run time, so executables are linked with those symbols left unresolved.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS llamacpp-sensenova-loop-on
ARG SENSENOVA_LOOP_LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
ARG SENSENOVA_LOOP_LLAMA_CPP_REVISION=b7146929e8d33336bd647fb71c8a993b0e2a84b2
# 86 is the RTX 30 series. Use a semicolon-separated list for other GPUs.
ARG CUDA_ARCHITECTURES=86
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake git build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN git init /src \
    && git -C /src remote add origin "${SENSENOVA_LOOP_LLAMA_CPP_REPO}" \
    && git -C /src fetch --depth 1 origin "${SENSENOVA_LOOP_LLAMA_CPP_REVISION}" \
    && git -C /src checkout --detach FETCH_HEAD
RUN cmake -S /src -B /src/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_WEBUI=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_TOOLS_INSTALL=OFF \
    -DLLAMA_TESTS_INSTALL=OFF \
    && cmake --build /src/build --config Release --target llama-server -j"${BUILD_JOBS}" \
    && cmake --install /src/build --prefix /opt/engine \
    && install -D -m 755 /src/build/bin/llama-server /opt/engine/bin/llama-server

FROM scratch AS llamacpp-sensenova-loop-off
WORKDIR /opt/engine

FROM llamacpp-sensenova-loop-${ENGINE_LLAMACPP_SENSENOVA_LOOP} AS llamacpp-sensenova-loop

# Upstream llama.cpp at a pinned commit that has Qwen4 support. Linked the same way.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS llamacpp
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_CPP_REVISION=59b716523f1ba73be12a9f0f51eb4c072b7fa523
ARG CUDA_ARCHITECTURES=86
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake git build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN git init /src \
    && git -C /src remote add origin "${LLAMA_CPP_REPO}" \
    && git -C /src fetch --depth 1 origin "${LLAMA_CPP_REVISION}" \
    && git -C /src checkout --detach FETCH_HEAD
RUN cmake -S /src -B /src/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_WEBUI=OFF \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_TOOLS_INSTALL=OFF \
    -DLLAMA_TESTS_INSTALL=OFF \
    && cmake --build /src/build --config Release --target llama-server -j"${BUILD_JOBS}" \
    && cmake --install /src/build --prefix /opt/engine \
    && install -D -m 755 /src/build/bin/llama-server /opt/engine/bin/llama-server

# SenseNova Loop support lives in an unmerged LightLLM pull request (ModelTC/LightLLM#1757).
# This builds its branch at a pinned commit with the 4-bit KV cache patch.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867 AS lightllm-sensenova-loop-on
ARG LIGHTLLM_REPO=https://github.com/wangshiyu119/LightLLM.git
ARG LIGHTLLM_REVISION=7826352c45143f6d4b2b081e20e7495adec4f8f4
ARG LIGHTLLM_PYTHON_VERSION=3.10
ARG LIGHTLLM_VLLM_VERSION=0.22.1
ARG MICROMAMBA_VERSION=2.3.0
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl bzip2 git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}" \
    | tar -xj -C /usr/local bin/micromamba
RUN micromamba create -y -p /opt/engines/lightllm-sensenova-loop/env -c conda-forge \
    "python=${LIGHTLLM_PYTHON_VERSION}" pip \
    && micromamba clean -ya
RUN git init /opt/engines/lightllm-sensenova-loop/src \
    && git -C /opt/engines/lightllm-sensenova-loop/src remote add origin "${LIGHTLLM_REPO}" \
    && git -C /opt/engines/lightllm-sensenova-loop/src fetch --depth 1 origin "${LIGHTLLM_REVISION}" \
    && git -C /opt/engines/lightllm-sensenova-loop/src checkout --detach FETCH_HEAD
COPY engines/lightllm-sensenova-loop/int4-kv.patch /tmp/int4-kv.patch
RUN git -C /opt/engines/lightllm-sensenova-loop/src apply /tmp/int4-kv.patch
# LightLLM's AWQ path uses vLLM's kernels; vLLM's dependencies conflict with
# the pinned requirements, so it is installed without them.
RUN /opt/engines/lightllm-sensenova-loop/env/bin/pip install --no-cache-dir \
    -r /opt/engines/lightllm-sensenova-loop/src/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    && /opt/engines/lightllm-sensenova-loop/env/bin/pip install --no-cache-dir \
    --no-deps "vllm==${LIGHTLLM_VLLM_VERSION}" \
    && /opt/engines/lightllm-sensenova-loop/env/bin/pip install --no-cache-dir \
    cbor2==6.3.0 gguf==0.19.0 openai-harmony==0.0.8 \
    && /opt/engines/lightllm-sensenova-loop/env/bin/pip install --no-cache-dir \
    --no-deps -e /opt/engines/lightllm-sensenova-loop/src

FROM scratch AS lightllm-sensenova-loop-off
WORKDIR /opt/engines/lightllm-sensenova-loop

FROM lightllm-sensenova-loop-${ENGINE_LIGHTLLM_SENSENOVA_LOOP} AS lightllm-sensenova-loop

# TensorFold is distributed as a release binary. Image input (--vision) loads
# cuBLASLt 13 and exact releases of the JPEG and WebP decoders at run time.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS tensorfold-on
ARG TENSORFOLD_VERSION=1.3.8
ARG TENSORFOLD_SHA256=b79df3b9bd9369fa5ef5627a5a245e4c15a799d69beb8bb10a5467df270f1939
ARG TENSORFOLD_CUBLAS_VERSION=13.1.1.3
ARG LIBJPEG_TURBO_REVISION=9217719d3a58633923b096af4c1d50d304768a64
ARG LIBWEBP_REVISION=4fa21912338357f89e4fd51cf2368325b59e9bd9
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl cmake git build-essential nasm python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/tensorfold.tar.gz \
    "https://github.com/ashhart/TensorFold/releases/download/v${TENSORFOLD_VERSION}/tensorfold-${TENSORFOLD_VERSION}-linux-x86_64.tar.gz" \
    && echo "${TENSORFOLD_SHA256}  /tmp/tensorfold.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/engine \
    && tar -xzf /tmp/tensorfold.tar.gz -C /opt/engine --strip-components=1 \
    && rm /tmp/tensorfold.tar.gz
RUN python3 -m pip download --no-deps --only-binary=:all: -d /tmp/cublas \
    "nvidia-cublas==${TENSORFOLD_CUBLAS_VERSION}" \
    && python3 -m zipfile -e /tmp/cublas/*.whl /tmp/cublas/x \
    && install -m 755 /tmp/cublas/x/nvidia/cu13/lib/libcublasLt.so.13 /opt/engine/lib/ \
    && rm -rf /tmp/cublas
# libjpeg-turbo 3.1.4.1: TensorFold refuses any other release.
RUN git init /src/libjpeg-turbo \
    && git -C /src/libjpeg-turbo remote add origin https://github.com/libjpeg-turbo/libjpeg-turbo.git \
    && git -C /src/libjpeg-turbo fetch --depth 1 origin "${LIBJPEG_TURBO_REVISION}" \
    && git -C /src/libjpeg-turbo checkout --detach FETCH_HEAD \
    && cmake -S /src/libjpeg-turbo -B /src/libjpeg-turbo/build -DCMAKE_BUILD_TYPE=Release -DENABLE_STATIC=OFF \
    && cmake --build /src/libjpeg-turbo/build --target turbojpeg -j"${BUILD_JOBS}" \
    && cp -a /src/libjpeg-turbo/build/libturbojpeg.so.0* /opt/engine/lib/
# libwebp 1.6.0.
RUN git init /src/libwebp \
    && git -C /src/libwebp remote add origin https://github.com/webmproject/libwebp.git \
    && git -C /src/libwebp fetch --depth 1 origin "${LIBWEBP_REVISION}" \
    && git -C /src/libwebp checkout --detach FETCH_HEAD \
    && cmake -S /src/libwebp -B /src/libwebp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    && cmake --build /src/libwebp/build --target webpdecoder -j"${BUILD_JOBS}" \
    && cp -a /src/libwebp/build/libwebpdecoder.so.3* /opt/engine/lib/

FROM scratch AS tensorfold-off
WORKDIR /opt/engine

FROM tensorfold-${ENGINE_TENSORFOLD} AS tensorfold

FROM rust:1.98.0-slim-bookworm@sha256:1469a27c125cb5a3aebfa4f4e4665d935b02fb72cc093b2c974b3d740e43f157 AS service
ARG BUILD_JOBS=2
ENV CARGO_BUILD_JOBS=${BUILD_JOBS}
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests
RUN cargo build --locked --release --bin model-service

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_DEVICE_ORDER=PCI_BUS_ID
# gcc and libc6-dev: Triton compiles its kernel launchers at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libstdc++6 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=llamacpp-sensenova-loop /opt/engine/ /opt/engines/llamacpp-sensenova-loop/
COPY --from=llamacpp /opt/engine/ /opt/engines/llamacpp/
COPY --from=lightllm-sensenova-loop /opt/engines/lightllm-sensenova-loop/ /opt/engines/lightllm-sensenova-loop/
COPY --from=tensorfold /opt/engine/ /opt/engines/tensorfold/
COPY --from=service /build/target/release/model-service /usr/local/bin/model-service
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/model-service"]
