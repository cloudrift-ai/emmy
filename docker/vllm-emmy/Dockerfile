# vLLM serving image with the emmy embedding plugin baked in.
#
# Build from the repo root (the wheel must exist first — `make wheel`):
#   make vllm-emmy-image          # builds cloudriftai/vllm-emmy:<vllm-ver>-<git-sha>
#   make vllm-emmy-push
#
# Serve (same entrypoint as the stock image, plus the plugin flags):
#   docker run --gpus all -p 8000:8000 cloudriftai/vllm-emmy:TAG \
#     --model Qwen/Qwen3-Embedding-0.6B --runner pooling --enforce-eager \
#     --max-model-len 4096 --hf-overrides '{"architectures":["EmmyEmbedModel"]}'
ARG VLLM_VERSION=v0.23.0
ARG BASE_IMAGE=vllm/vllm-openai:${VLLM_VERSION}

# The wheel carries the runtime extension, built against the image's own Python and libc from
# the sdist ``make wheel`` produced: a Rust toolchain in a throwaway stage, one build.
FROM ${BASE_IMAGE} AS runtime-builder
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH=/root/.cargo/bin:$PATH
COPY dist/emmy_ml-*.tar.gz /src/
RUN pip wheel --no-cache-dir --no-deps -w /wheels /src/emmy_ml-*.tar.gz

FROM ${BASE_IMAGE}

# The SM70 1Cat base has CUDA runtime libraries but no ptxas (NVIDIA ships it in
# the cuda-nvcc package). Pass CUDA_COMPILER_VERSION=12-8 when building it for Emmy.
ARG CUDA_COMPILER_VERSION=
RUN if [ -n "$CUDA_COMPILER_VERSION" ]; then \
      apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-${CUDA_COMPILER_VERSION} cuda-cudart-dev-${CUDA_COMPILER_VERSION} \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# The emmy wheel installs --no-deps so the image's pinned torch /
# transformers / numpy (vLLM's own dependency set) are never touched; the
# runtime deps the serving path actually uses are added explicitly. Keep the
# base image's huggingface_hub and dependency versions: the Volta 1Cat image
# pins transformers 4.x with huggingface_hub 0.x. cppyy is
# deliberately absent — the CUDA serving path assembles its PTX via ptxas only.
# (vllm-openai:v0.23.0 ships CUDA 13.0 + ptxas and transformers 5.12; the compile
# pin wants 5.19, whose GDN cache protocol the tracer follows, so it is installed on
# top. A base that ships a newer one keeps it: its vLLM is built against it, and the
# architectures it adds, such as Qwen4's, trace only there.) CatBoost loads SciPy and
# pandas for prediction, so its dependencies must be
# installed for the schedule prior to load at serving boot.
# frozendict is imported by the tensor IR itself, so every
# serving boot needs it; only the stock image happened to carry it transitively,
# and a fork base (1Cat-vLLM on Volta) fails at model construction without it.
COPY --from=runtime-builder /wheels/emmy_ml-*.whl /tmp/wheels/
RUN pip install --no-cache-dir --no-deps /tmp/wheels/emmy_ml-*.whl \
    && { python3 -c 'import sys, transformers as t; sys.exit(tuple(map(int, t.__version__.split(".")[:2])) < (5, 19))' \
         || pip install --no-cache-dir "transformers>=5.19,<5.20"; } \
    && pip install --no-cache-dir catboost==1.2.10 \
    && pip install --no-cache-dir --no-deps pyyaml httpx safetensors frozendict \
    && rm -rf /tmp/wheels

# Compiled-cubin cache under the HF cache mount (compose mounts the model dir
# there), so container restarts on the same VM skip recompiles. Recipes can
# override via extra_env.
ENV EMMY_CUBIN_CACHE=/root/.cache/huggingface/emmy-cubins
