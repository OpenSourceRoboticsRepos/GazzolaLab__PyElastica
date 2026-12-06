# PyElastica (RAL 2021, "Elastica: A Compliant Mechanics Environment for Soft Robotic Control")
# OSRR replication image: CPU-only, headless.
#
# Contents
#   /opt/PyElastica          this repository, pip-installed (current PyElastica, Python 3.12) + pytest
#   /opt/paper-env           Python 3.8 venv with pyelastica==0.1.0.post5 (version pinned by the paper's
#                            RL repo) + gym, used to step the paper's four control-case environments
#   /opt/Elastica-RL-control Case1..Case4 code of GazzolaLab/Elastica-RL-control (pinned commit, sparse)
#
# Build:
#   docker build --progress=plain -t osrr/gazzolalab__pyelastica:demo .
# Run the full demo (pytest -n 3, physics validation vs analytical solutions, the paper's 4 control-case
# environments stepped with random actions; NO reinforcement-learning training):
#   docker run --rm --cpus=3 --name osrr_pyelastica osrr/gazzolalab__pyelastica:demo
# Options (env vars): SKIP_PYTEST=1, SKIP_RL_ENVS=1, FULL=1 (also run the 10.5M-step helical buckling case, ~8 min),
#   CASES=speed,timoshenko,butterfly,cantilever,snake,helical (subset of physics checks),
#   mount -v $PWD/out:/out to keep the validation figures.
# Ends with "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    MPLBACKEND=Agg \
    NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
    PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# --- paper-era environment: pyelastica 0.1.0.post5 + the RL-control environments (no stable-baselines,
#     no TensorFlow: training is out of scope) -----------------------------------------------------
RUN pip install uv && uv venv --python 3.8 /opt/paper-env \
    && VIRTUAL_ENV=/opt/paper-env uv pip install "numpy==1.20.3" "numba==0.53.1" "llvmlite==0.36.0" \
         "scipy==1.6.3" "matplotlib==3.3.4" "pillow==8.4.0" "tqdm" "gym==0.26.2" "pyelastica==0.1.0.post5"
ARG RL_COMMIT=1e708f889b81c572ba4d78d2df7213688e0e7ee3
RUN git clone --filter=blob:none --no-checkout https://github.com/GazzolaLab/Elastica-RL-control.git /opt/Elastica-RL-control \
    && cd /opt/Elastica-RL-control && git sparse-checkout set Case1 Case2 Case3 Case4 \
    && git checkout -q ${RL_COMMIT} && rm -rf .git

# --- current PyElastica (this repo) ---------------------------------------------------------------
COPY . /opt/PyElastica
WORKDIR /opt/PyElastica
RUN pip install -e . && pip install pytest pytest-xdist pytest-mock pytest-rng

CMD ["bash", "/opt/PyElastica/docker/run_demo.sh"]
