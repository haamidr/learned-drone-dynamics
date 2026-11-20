# safe-control-gym (learnsyslab, pinned) + this repo's training dependencies, in Linux:
# the benchmark supports Ubuntu/macOS only.
#
#   docker build -t scg-bench benchmarks/safe_control_gym
#   docker run --rm -v "$PWD:/work" -w /work scg-bench python -m benchmarks.safe_control_gym.run
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential libgmp-dev && rm -rf /var/lib/apt/lists/*

# CPU-only torch, held for every later install by a constraints file: safe-control-gym lists
# torch, and pip would otherwise swap in the CUDA build with several GB of NVIDIA libraries.
# 2.14.1 satisfies its "^2.8".
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN echo "torch==2.14.1+cpu" > /etc/pip-constraints.txt && pip install torch==2.14.1+cpu

# pycddlib 2.x as in its pyproject.toml (setup.py leaves it open; 3.x needs system cddlib)
ARG SCG_COMMIT=6b5391d014f36fdfa0f9d22d92c77387e5274308
RUN git clone https://github.com/learnsyslab/safe-control-gym.git /opt/safe-control-gym \
    && cd /opt/safe-control-gym && git checkout "$SCG_COMMIT" \
    && pip install "pycddlib>=2.1,<3" \
    && pip install -e .

# this repo's own training needs (no MLflow server, just the library)
RUN pip install mlflow==3.18.0 onnx==1.23.2 onnxruntime==1.23.2

# fail the build if CUDA libraries got in anyway
RUN ! pip list 2>/dev/null | grep -i nvidia

# the C++ planner (ilqr_cpp/): Eigen headers and pybind11; built from the mounted repo with
#   docker run --rm -v "$PWD:/work" -w /work/ilqr_cpp scg-bench python setup.py build_ext --inplace
RUN apt-get update && apt-get install -y --no-install-recommends libeigen3-dev \
    && rm -rf /var/lib/apt/lists/* && pip install pybind11==3.0.1
