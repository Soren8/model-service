# syntax=docker/dockerfile:1.7

# Optional engines, "on" or "off". An engine that is off is not built and its
# directory under /opt/engines/ is empty.
ARG ENGINE_LLAMACPP_SENSENOVA_LOOP=off
ARG ENGINE_LIGHTLLM_SENSENOVA_LOOP=off
ARG ENGINE_TENSORFOLD=off
ARG ENGINE_VLLM_QWEN4=off
ARG ENGINE_VLLM_MUSE=off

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

# Qwen4-35B-A3B on two RTX 3090s. vLLM 0.1.dev26393+gf247de72b ships only in the
# vllm/vllm-openai:qwen4 image (index sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286,
# linux/amd64 manifest sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae).
# Its vllm package is layer 31 of that manifest; only that blob is fetched, and the
# package runs on Python 3.12 with the dependencies in requirements.txt. On top: the
# sm_86 kernel overlays of lulakien/qwen4-35b-a3b-2x3090, the 4-bit KV patches, and
# the looped-depth plugin of jasontitus/loopedqwen patched for tensor parallel.
# The FlashInfer modules and the all-reduce extension that would otherwise compile
# at first start are built here for sm_86.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867 AS vllm-qwen4-on
ARG VLLM_QWEN4_IMAGE=vllm/vllm-openai
ARG VLLM_QWEN4_LAYER=sha256:bd5b5a3d2a3a73eb250041f821be1e681afbba9f113bd66dec26af723556d825
ARG VLLM_QWEN4_PYTHON=3.12.16
ARG VLLM_QWEN4_OVERLAYS="skinny86 hostar_ce hostll draftw8 qsa86 w8dense pov gdn86 hcfuse moefast"
ARG QWEN4_OVERLAYS_REPO=https://github.com/lulakien/qwen4-35b-a3b-2x3090.git
ARG QWEN4_OVERLAYS_REVISION=27e70cc2c2ddf1fac3daa002b1bd34e552619e3f
ARG LOOPEDQWEN_REPO=https://github.com/jasontitus/loopedqwen.git
ARG LOOPEDQWEN_REVISION=33bc0dacf2509f761767db10661c7701b78a5907
ARG UV_VERSION=0.13.12
# SHA-256 of the uv executable inside the release archive.
ARG UV_SHA256=c08c4ed6732dbf98df97084193c0bf37e377ffac7ea84be32e6ffd00e04c4b33
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/engines/vllm-qwen4/python \
    UV_PYTHON_DOWNLOADS=manual \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    VLLM_QWEN4_SITE=/opt/engines/vllm-qwen4/venv/lib/python3.12/site-packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/uv.tar.gz \
    "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
    && tar -xzf /tmp/uv.tar.gz -C /tmp \
    && echo "${UV_SHA256}  /tmp/uv-x86_64-unknown-linux-gnu/uv" | sha256sum -c - \
    && install -m 755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv \
    && rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu
RUN uv python install "${VLLM_QWEN4_PYTHON}" \
    && uv venv --python "${VLLM_QWEN4_PYTHON}" --python-preference only-managed /opt/engines/vllm-qwen4/venv
COPY engines/vllm-qwen4/requirements.txt /tmp/vllm-qwen4-requirements.txt
# torch and the CUDA 13 wheels come from the cu132 index, everything else from PyPI.
RUN uv pip install --python /opt/engines/vllm-qwen4/venv/bin/python --no-deps \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu132 \
    --index-strategy unsafe-best-match \
    -r /tmp/vllm-qwen4-requirements.txt \
    && rm /tmp/vllm-qwen4-requirements.txt
RUN token=$(curl -fsSL "https://auth.docker.io/token?service=registry.docker.io&scope=repository:${VLLM_QWEN4_IMAGE}:pull" \
        | sed -n 's/.*"token" *: *"\([^"]*\)".*/\1/p') \
    && curl -fsSL -H "Authorization: Bearer ${token}" -o /tmp/vllm-layer.tar.gz \
        "https://registry-1.docker.io/v2/${VLLM_QWEN4_IMAGE}/blobs/${VLLM_QWEN4_LAYER}" \
    && echo "${VLLM_QWEN4_LAYER#sha256:}  /tmp/vllm-layer.tar.gz" | sha256sum -c - \
    && mkdir /tmp/vllm-layer \
    && tar -xzf /tmp/vllm-layer.tar.gz -C /tmp/vllm-layer usr/local/lib/python3.14/dist-packages \
    && cp -a /tmp/vllm-layer/usr/local/lib/python3.14/dist-packages/. "${VLLM_QWEN4_SITE}/" \
    && find "${VLLM_QWEN4_SITE}/vllm" -name __pycache__ -prune -exec rm -rf {} + \
    && rm -rf /tmp/vllm-layer /tmp/vllm-layer.tar.gz
# Unpatched vllm package for engine `vllm`, which puts it first on PYTHONPATH.
RUN mkdir -p /opt/engines/vllm-qwen4/stock \
    && cp -a "${VLLM_QWEN4_SITE}/vllm" /opt/engines/vllm-qwen4/stock/vllm
COPY engines/vllm-qwen4/ /tmp/vllm-qwen4/
RUN git init /src/overlays \
    && git -C /src/overlays remote add origin "${QWEN4_OVERLAYS_REPO}" \
    && git -C /src/overlays fetch --depth 1 origin "${QWEN4_OVERLAYS_REVISION}" \
    && git -C /src/overlays checkout --detach FETCH_HEAD \
    && sh /tmp/vllm-qwen4/apply-overlays.sh /src/overlays/patches "${VLLM_QWEN4_SITE}" \
        /opt/engines/vllm-qwen4/overlay ${VLLM_QWEN4_OVERLAYS} \
    && cd "${VLLM_QWEN4_SITE}" \
    && git apply /tmp/vllm-qwen4/kv4.patch \
    && git apply /tmp/vllm-qwen4/kv4-indexer.patch
RUN git init /src/loopedqwen \
    && git -C /src/loopedqwen remote add origin "${LOOPEDQWEN_REPO}" \
    && git -C /src/loopedqwen fetch --depth 1 origin "${LOOPEDQWEN_REVISION}" \
    && git -C /src/loopedqwen checkout --detach FETCH_HEAD \
    && git -C /src/loopedqwen apply /tmp/vllm-qwen4/looped-plugin-tp.patch \
    && uv pip install --python /opt/engines/vllm-qwen4/venv/bin/python --no-deps --no-build-isolation \
        /src/loopedqwen/vllm_looped_qwen38
# CUDA_HOME for the JIT builds: the CUDA 13 toolkit wheels, plus the unversioned
# libcudart.so that extension links ask for.
RUN cu13="${VLLM_QWEN4_SITE}/nvidia/cu13" home=/opt/engines/vllm-qwen4/cuda13-home \
    && mkdir -p "${home}/lib64" \
    && ln -s "${cu13}/bin" "${cu13}/include" "${cu13}/nvvm" "${home}/" \
    && ln -s "${cu13}"/lib/* "${home}/lib64/" \
    && ln -s libcudart.so.13 "${home}/lib64/libcudart.so" \
    && cp -a /tmp/vllm-qwen4/shmfix /opt/engines/vllm-qwen4/shmfix
# Same CUDA_HOME, cache paths and arch list as the engine entry in
# config/example.toml, so the server finds both builds up to date.
RUN export CUDA_HOME=/opt/engines/vllm-qwen4/cuda13-home \
        FLASHINFER_WORKSPACE_BASE=/opt/engines/vllm-qwen4/cache \
        FLASHINFER_CUDA_ARCH_LIST=8.6 \
        HOSTAR_BUILD_DIR=/opt/engines/vllm-qwen4/cache/hostar-build \
        MAX_JOBS="${BUILD_JOBS}" \
        PATH="/opt/engines/vllm-qwen4/venv/bin:/opt/engines/vllm-qwen4/cuda13-home/bin:${PATH}" \
    && /opt/engines/vllm-qwen4/venv/bin/python -c "import sys; \
from flashinfer.jit.qsa_sparse_paged import gen_qsa_sparse_paged_module; \
from flashinfer.jit.topk import gen_topk_module; \
[g().build_and_load() for g in (gen_qsa_sparse_paged_module, gen_topk_module)]; \
sys.path.insert(0, '/opt/engines/vllm-qwen4/overlay/hostar'); \
import hostar; hostar.ext()" \
    && rm -rf /src /tmp/vllm-qwen4

FROM scratch AS vllm-qwen4-off
WORKDIR /opt/engines/vllm-qwen4

FROM vllm-qwen4-${ENGINE_VLLM_QWEN4} AS vllm-qwen4

# Muse Glimmer 1.5 30B NVFP4 + DFlash-2 on one or two RTX 3090s (sm_86).
# Uses pinned nightly vLLM 0.36.0rc1.dev648+g1d6fc7f9a with the SM86 FP8 E5M2
# Split-KV kernel + zero-sync/FULL-CG FlashInfer patch (sm86-fp8-splitkv.patch).
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867 AS vllm-muse-on
ARG VLLM_MUSE_COMMIT=1d6fc7f9a8b53b846348326ddf8ed9b91340a260
ARG VLLM_MUSE_WHEEL_URL="https://wheels.vllm.ai/${VLLM_MUSE_COMMIT}/vllm-0.36.0rc1.dev648%2Bg1d6fc7f9a-cp311-abi3-manylinux_2_28_x86_64.whl"
ARG VLLM_MUSE_WHEEL_SHA256=f529e3aefdc40cac3344ad6fa527b6323f67dd628c196b0fa9ab1360e8527b1b
ARG VLLM_MUSE_PYTHON=3.12.16
ARG UV_VERSION=0.13.12
ARG UV_SHA256=c08c4ed6732dbf98df97084193c0bf37e377ffac7ea84be32e6ffd00e04c4b33
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/engines/vllm-muse/python \
    UV_PYTHON_DOWNLOADS=manual \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    VLLM_MUSE_SITE=/opt/engines/vllm-muse/venv/lib/python3.12/site-packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/uv.tar.gz \
    "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
    && tar -xzf /tmp/uv.tar.gz -C /tmp \
    && echo "${UV_SHA256}  /tmp/uv-x86_64-unknown-linux-gnu/uv" | sha256sum -c - \
    && install -m 755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv \
    && rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu
RUN uv python install "${VLLM_MUSE_PYTHON}" \
    && uv venv --python "${VLLM_MUSE_PYTHON}" --python-preference only-managed /opt/engines/vllm-muse/venv
COPY engines/vllm-muse/requirements.txt /tmp/vllm-muse-requirements.txt
RUN uv pip install --python /opt/engines/vllm-muse/venv/bin/python --no-deps \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    -r /tmp/vllm-muse-requirements.txt \
    && rm /tmp/vllm-muse-requirements.txt
RUN curl -fsSL -o /tmp/vllm-0.36.0rc1.dev648+g1d6fc7f9a-cp311-abi3-manylinux_2_28_x86_64.whl \
    "${VLLM_MUSE_WHEEL_URL}" \
    && echo "${VLLM_MUSE_WHEEL_SHA256}  /tmp/vllm-0.36.0rc1.dev648+g1d6fc7f9a-cp311-abi3-manylinux_2_28_x86_64.whl" | sha256sum -c - \
    && uv pip install --python /opt/engines/vllm-muse/venv/bin/python --no-deps \
    /tmp/vllm-0.36.0rc1.dev648+g1d6fc7f9a-cp311-abi3-manylinux_2_28_x86_64.whl \
    && rm /tmp/vllm-0.36.0rc1.dev648+g1d6fc7f9a-cp311-abi3-manylinux_2_28_x86_64.whl
COPY engines/vllm-muse/ /tmp/vllm-muse/
RUN cd "${VLLM_MUSE_SITE}" \
    && git apply /tmp/vllm-muse/sm86-fp8-splitkv.patch \
    && find "${VLLM_MUSE_SITE}/vllm" -name __pycache__ -prune -exec rm -rf {} +
RUN cu13="${VLLM_MUSE_SITE}/nvidia/cu13" home=/opt/engines/vllm-muse/cuda13-home \
    && mkdir -p "${home}/lib64" \
    && ln -s "${cu13}/bin" "${cu13}/include" "${cu13}/nvvm" "${home}/" \
    && ln -s "${cu13}"/lib/* "${home}/lib64/" \
    && ln -s libcudart.so.13 "${home}/lib64/libcudart.so" \
    && cp -a /tmp/vllm-muse/shmfix /opt/engines/vllm-muse/shmfix
RUN export CUDA_HOME=/opt/engines/vllm-muse/cuda13-home \
        FLASHINFER_WORKSPACE_BASE=/opt/engines/vllm-muse/cache \
        FLASHINFER_CUDA_ARCH_LIST=8.6 \
        MAX_JOBS="${BUILD_JOBS}" \
        PATH="/opt/engines/vllm-muse/venv/bin:/opt/engines/vllm-muse/cuda13-home/bin:${PATH}" \
    && /opt/engines/vllm-muse/venv/bin/python -c "\
from flashinfer.jit.topk import gen_topk_module; \
gen_topk_module().build_and_load()" \
    && rm -rf /tmp/vllm-muse

FROM scratch AS vllm-muse-off
WORKDIR /opt/engines/vllm-muse

FROM vllm-muse-${ENGINE_VLLM_MUSE} AS vllm-muse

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
# gcc and libc6-dev: Triton compiles its kernel launchers at runtime. g++: vLLM
# engines rebuild their prebuilt CUDA extensions if a build flag changes.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgomp1 libstdc++6 gcc g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=llamacpp-sensenova-loop /opt/engine/ /opt/engines/llamacpp-sensenova-loop/
COPY --from=llamacpp /opt/engine/ /opt/engines/llamacpp/
COPY --from=lightllm-sensenova-loop /opt/engines/lightllm-sensenova-loop/ /opt/engines/lightllm-sensenova-loop/
COPY --from=tensorfold /opt/engine/ /opt/engines/tensorfold/
COPY --from=vllm-qwen4 /opt/engines/vllm-qwen4/ /opt/engines/vllm-qwen4/
COPY --from=vllm-muse /opt/engines/vllm-muse/ /opt/engines/vllm-muse/
COPY --from=service /build/target/release/model-service /usr/local/bin/model-service
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/model-service"]
