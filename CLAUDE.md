# CLAUDE.md

## What this is

PyElastica: Python implementation of Elastica, a simulator for assemblies of slender 1D structures
(Cosserat rods: bend, twist, stretch, shear) with contact, friction, muscle torques, slender-body
hydrodynamics, joints and rigid bodies. Numerics are numba-jitted NumPy kernels with symplectic
(PositionVerlet, PEFRL) time steppers.

Companion code of the RAL 2021 paper "Elastica: A Compliant Mechanics Environment for Soft Robotic
Control" (Naughton et al., doi 10.1109/LRA.2021.3063698). The paper's four RL control cases (Gym
environments + stable-baselines TRPO/PPO/DDPG/TD3/SAC training) live in a separate repository,
GazzolaLab/Elastica-RL-control, which pins `pyelastica==0.1.0.post5`; this repo is now v1.0.1 (2026).

## Build / install

- `pip install -e .` (Python >= 3.11; deps numba, numpy, scipy, matplotlib, tqdm, cma).
  Upstream dev workflow uses `uv` (`make install-dev-deps`, `uv.lock`).
- Tests: `pytest -n 3 tests` (needs pytest, pytest-xdist, pytest-mock, pytest-rng).
- `backend/` is an optional C++ backend (elasticapp-style, CMake), not needed for Python use.

## Run

- Examples: `examples/<Case>/*.py` are plain scripts (`python run_timoshenko.py`); they plot with
  matplotlib (use `MPLBACKEND=Agg` headless). `examples/run_all_examples.sh` runs all of them.
- Validation cases with analytical/reference solutions: TimoshenkoBeamCase, AxialStretchingCase,
  HelicalBucklingCase, CantileverTransversalLoadCase, CantileverDistributedLoad,
  TumblingUnconstrainedRod, FrictionValidationCases, ButterflyCase (energy conservation).

## Architecture

- `elastica/rod/` Cosserat rod (`CosseratRod.straight_rod`, `ring_rod`), `rigidbody/`.
- `elastica/modules/` mixins composing a simulator: `BaseSystemCollection` + `Constraints`,
  `Forcing`, `Connections`, `Contact`, `Damping`, `CallBacks`; usage
  `sim.constrain(rod).using(OneEndFixedBC, ...)`, `sim.finalize()`.
- `elastica/boundary_conditions.py`, `external_forces.py`, `dissipation.py`, `joint.py`,
  `contact_forces.py`, `interaction.py`, `callback_functions.py`.
- `elastica/timestepper/` symplectic steppers; `ea.integrate(...)` or `stepper.step(sim, t, dt)`.
- `elastica/experimental/` parallel connections etc.

## Docker (replication)

- `Dockerfile` (python:3.12-slim, CPU only). Two Python environments in one image:
  system Python 3.12 with this repo (editable) + pytest, and `/opt/paper-env` (Python 3.8 via uv,
  `pyelastica==0.1.0.post5`, numba 0.53, gym 0.26) with Case1..Case4 of Elastica-RL-control
  (pinned commit 1e708f8, sparse clone) in `/opt/Elastica-RL-control`.
- `docker/run_demo.sh` (default CMD): pytest -n 3; `docker/validate_physics.py` (Timoshenko
  vs analytical, butterfly energy conservation, cantilever transversal load vs reference,
  continuum snake speed, per-step timing; `FULL=1` adds the 10.5M-step helical buckling case);
  `docker/rl_envs_random.py` steps the paper's 4 control environments with random actions
  (no RL training). Prints `[demo] RESULT: PASS|FAIL`.
- Build: `docker build --progress=plain -t osrr/gazzolalab__pyelastica:demo .`
- Run: `docker run --rm --cpus=3 --name osrr_pyelastica -v $PWD/out:/out osrr/gazzolalab__pyelastica:demo`
