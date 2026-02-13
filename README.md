# cookcopilot

CookCopilot is a starter repository for building a video-grounded cooking assistant.

It includes ingestion, vision, audio, and retrieval scaffolding plus a smoke test
entrypoint to validate configuration and model loading.

## Setup (Conda, recommended)

This project depends on `inference`, which is not available for Python 3.13.
Use Python 3.10 with Conda:

```bash
conda env create -f environment.yml
conda activate cookcopilot
```

To refresh an existing environment after dependency changes:

```bash
conda env update -f environment.yml --prune
```

Run smoke test:

```bash
cookcopilot-smoke
```

Create `./.env` (repo root) from `./.env.example` and set:

```env
ROBOFLOW_API_KEY=...
ROBOFLOW_MODEL_ID=yolov8n-640
```

`ROBOFLOW_MODEL_ID` is preferred; `MODEL_ID` is still accepted for backward compatibility.

If your shell exports ROS/CUDA library paths in `LD_LIBRARY_PATH`, prefer:

```bash
LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6" cookcopilot-smoke
```
