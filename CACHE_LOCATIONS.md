# Cache locations

The service keeps no cache and writes nothing outside its container. Model
files are read-only bind mounts (`MODEL_DIR` and the Hugging Face cache
`HF_CACHE_DIR` in `.env`). Engine `vllm-qwen4`
writes its Triton and vLLM kernel caches to the container's own filesystem
(`/root/.triton`, `/root/.cache`, `/opt/engines/vllm-qwen4/cache`); they are
lost when the container is recreated.

Image builds use only the Docker daemon's layer cache: no BuildKit cache
mounts, named volumes or host cache directories.
