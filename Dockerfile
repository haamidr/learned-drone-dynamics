# Serves the learned dynamics model over HTTP, with onnxruntime: no torch in the image.
#
#   python -m src.export_model @champion           # writes models/current (needed by the build)
#   docker build -t drone-dynamics-api .
#   docker run -p 8000:8000 drone-dynamics-api     # http://localhost:8000/docs
#
# To serve a different model without rebuilding, mount it over the baked-in one:
#   docker run -p 8000:8000 -v "$PWD/models/current:/app/models/current:ro" drone-dynamics-api

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# the API imports only these (src.serving loads torch lazily and never in onnx mode);
# alert_sink is the compose stack's Alertmanager receiver, run from this image
COPY src/__init__.py src/api.py src/serving.py src/monitor.py src/model_store.py src/simulator.py \
     src/alert_sink.py src/
# model.onnx (+ context.onnx) and onnx.json are what is served; model.pt is kept so the
# export can be checked against it (and the folder is the same as everywhere else)
COPY models/current/ models/current/

RUN useradd --create-home appuser
USER appuser

ENV MODEL_DIR=/app/models/current \
    MODEL_BACKEND=onnx
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# one worker on purpose: the live monitor and flight histories are per-process state
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
