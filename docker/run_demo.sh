#!/bin/bash
# OSRR replication demo for PyElastica (RAL 2021). Headless, CPU-only, self-terminating.
#  1. pytest test suite (3 workers)                       [SKIP_PYTEST=1 to skip]
#  2. physics validation vs analytical/reference solutions + speed (docker/validate_physics.py)
#  3. the paper's 4 RL control-case environments stepped with random actions, no training
#     (docker/rl_envs_random.py, pyelastica 0.1.0.post5 venv)  [SKIP_RL_ENVS=1 to skip]
set -u
export MPLBACKEND=Agg NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-3} OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
REPO=/opt/PyElastica
export OUT=${OUT:-/out}
mkdir -p "$OUT"
status=0
cd "$REPO"

if [ "${SKIP_PYTEST:-0}" != 1 ]; then
  echo "[demo] === 1/3 pytest (-n 3) ==="
  python -m pytest -n 3 -q -p no:cacheprovider tests 2>&1 | tail -n 15
  rc=${PIPESTATUS[0]}
  echo "[demo] pytest exit code $rc"
  [ "$rc" -eq 0 ] || status=1
fi

echo "[demo] === 2/3 physics validation ==="
python "$REPO/docker/validate_physics.py" || status=1

if [ "${SKIP_RL_ENVS:-0}" != 1 ]; then
  echo "[demo] === 3/3 paper control-case environments, random actions (no RL training) ==="
  /opt/paper-env/bin/python "$REPO/docker/rl_envs_random.py" ${RL_ARGS:-} 2>&1 | grep -v "^rate of change\|Warning\|warn("
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || status=1
fi

if [ $status -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $status
