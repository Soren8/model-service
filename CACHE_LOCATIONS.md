# Cache locations

The service keeps no cache and writes nothing outside its container. Model
files are a read-only bind mount (`MODEL_DIR` in `compose.example.yaml`).

Image builds use only the Docker daemon's layer cache: no BuildKit cache
mounts, named volumes or host cache directories.
