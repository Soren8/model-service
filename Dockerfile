# syntax=docker/dockerfile:1.7

# SenseNova Loop is not in a llama.cpp release yet. This engine builds the
# upstream pull request (ggml-org/llama.cpp#32588) at a pinned commit.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS llamacpp-sensenova-loop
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
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=llamacpp-sensenova-loop /opt/engine/ /opt/engines/llamacpp-sensenova-loop/
COPY --from=service /build/target/release/model-service /usr/local/bin/model-service
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/model-service"]
