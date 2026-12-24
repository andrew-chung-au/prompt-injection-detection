# Prompt-injection detector API: INT8 ONNX model + FastAPI, no torch.
#   docker build -t prompt-injection-detector .
#   docker run --rm -p 8000:8000 prompt-injection-detector
# The model is downloaded from the GitHub Release pinned in model_manifest.json
# (SHA-256 checked), so the build works from a fresh clone without training.
# The same image runs on AWS Lambda: the Lambda Web Adapter extension forwards
# invocations to uvicorn there, and does nothing anywhere else.

# --- build stage: serving dependencies from the lockfile + the pinned model
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY download_model.py model_manifest.json ./
RUN python download_model.py --dir /app/models/detector

# --- runtime stage: Python + the virtualenv + code + model, run as a non-root user
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/models/detector /app/models/detector
COPY detector.py predict.py ./
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MODEL_DIR=/app/models/detector PORT=8000 \
    AWS_LWA_PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/ping
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health', timeout=4)"
# sh expands $PORT (set by cloud platforms); exec makes uvicorn PID 1 so it gets SIGTERM and shuts down cleanly
CMD ["sh", "-c", "exec uvicorn predict:app --host 0.0.0.0 --port ${PORT}"]
