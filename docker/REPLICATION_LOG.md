---
venue: RAL
year: 2021
repo: GazzolaLab__PyElastica
url: https://github.com/GazzolaLab/PyElastica
commit: 2626d91
paper: "Elastica: A Compliant Mechanics Environment for Soft Robotic Control"
languages: Python (numba)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.sh, docker/validate_physics.py, docker/rl_envs_random.py
base_image: python:3.12-slim
gpu_required: "no"
data: "none (synthetic; paper's control-case code fetched from GazzolaLab/Elastica-RL-control @1e708f8, sparse clone of Case1-4 only)"
demo: "pytest -n 3; physics validation of the repo's examples vs analytical/reference solutions (Timoshenko, Euler-Bernoulli, cantilever transversal load, butterfly energy, continuum snake, optional helical buckling) + per-step timing; the paper's 4 RL control environments (pyelastica 0.1.0.post5) stepped for one full episode with random actions, no training"
run_command: docker build --progress=plain -t osrr/gazzolalab__pyelastica:demo . && docker run --rm --cpus=3 --name osrr_pyelastica osrr/gazzolalab__pyelastica:demo
result: partial
result_detail: "pytest 1772 passed/1 skipped/38 xfailed/8 xpassed; Timoshenko tip err 0.70% (shearable), Euler-Bernoulli 2.26% (dt=0.02dl; example's own unshearable rod diverges at dt=0.07dl); helical buckling envelope RMS 0.049 vs analytical (10.5M steps, 437 s); cantilever Linf 1.3e-2 -> 6.1e-3 (n=25 -> 50); snake 0.028 m/s; 39-48 us/step for a 100-element rod (load 9-13, --cpus=3); 4 paper control envs run full episodes with random actions; RL benchmark (TRPO/PPO/DDPG/TD3/SAC training) not run"
fixes: "paper-era env (Python 3.8 via uv, pyelastica==0.1.0.post5, numba 0.53.1, numpy 1.20.3) for the RL-control environments; pillow pinned to 8.4.0 (newer Pillow needs numpy.typing.NDArray); gym 0.26.2 instead of stable-baselines/TF1 (training out of scope); Timoshenko Euler-Bernoulli check rerun at dt=0.02dl because the example's unshearable rod is unstable at dt=0.07dl; butterfly energy check uses boundedness (diagnostic energy sum oscillates ~11% in both v1.0.1 and v0.1.0.post5)"
image_size: 1.16 GB
build_minutes: 2
work_minutes: 60
date: "2026-12-06"
---

## Summary

PyElastica is the Python Cosserat-rod simulator behind the RAL 2021 paper. The paper presents Elastica
as a soft-robot control environment and benchmarks five deep-RL algorithms on four control cases. The
RL code is in a separate repository, GazzolaLab/Elastica-RL-control, which pins `pyelastica==0.1.0.post5`
and `stable-baselines` (TensorFlow 1). This repository is now at v1.0.1 (commit 2626d91, 2026-11), five
years after the paper version.

I added a CPU-only `Dockerfile` with two Python environments. The first runs this repository (Python 3.12).
The second (`/opt/paper-env`, Python 3.8) has the paper-era pyelastica 0.1.0.post5 and the Case1 to Case4
environments of Elastica-RL-control.

The default `docker run` does three things:
1. runs the test suite with 3 workers;
2. runs the repository's validation examples and checks them numerically against analytical or reference
   solutions, and times the simulator;
3. steps the paper's four control environments for one full episode each, with random actions.

Everything passes. The result is `partial` because the paper's RL benchmark (policy training) is out of
scope and was not run.

## Repository

- `elastica/`: rods, rigid bodies, boundary conditions, forces, contact, damping, joints, symplectic
  time steppers (numba kernels).
- `examples/`: about 25 cases, several of them validation cases with analytical solutions.
- `tests/`: about 1800 pytest tests.
- `backend/`: an optional C++ backend (not used).
- No Docker files upstream.
- Companion repository for the paper: https://github.com/GazzolaLab/Elastica-RL-control (last commit
  1e708f8, 2022-12). It has Case1 to Case4 `set_environment.py` (gym Envs), the training scripts
  (stable-baselines TRPO/PPO1/DDPG/TD3/SAC), and the hyper-parameter tuning data
  (`supplementary_data`, monitor.csv, about 350 MB).

## Steps

1. I read the README, pyproject, examples and tests. I found the RL code in Elastica-RL-control through
   the GitHub API. Its `requirements.txt` pins `pyelastica == 0.1.0.post5` and `stable-baselines`. A full
   clone was very slow (350 MB of supplementary data), so the Dockerfile does a `--filter=blob:none`
   sparse checkout of Case1 to Case4 at the pinned commit.
2. Dockerfile: `python:3.12-slim`, `pip install -e .` plus pytest, pytest-xdist, pytest-mock and
   pytest-rng. Then `uv venv --python 3.8 /opt/paper-env` with numpy 1.20.3, numba 0.53.1, scipy 1.6.3,
   matplotlib 3.3.4, gym 0.26.2 and pyelastica 0.1.0.post5. The build took about 2 minutes; the image is
   1.16 GB.
3. First run of the RL environments: Case4 failed on import with
   `AttributeError: module 'numpy.typing' has no attribute 'NDArray'` (from the latest Pillow, through
   matplotlib). Fixed by pinning `pillow==8.4.0`. After that, all four environments construct, reset and
   step.
4. First full demo (`[demo] RESULT: FAIL`), 3 of 7 physics checks failed:
   - **Timoshenko, unshearable rod**: tip x = 206.6 instead of -0.044. The example builds a second,
     near-unshearable rod (G = E/0.3) with the same dt = 0.07·dl. That dt is above the explicit
     stability limit for that shear stiffness, so the rod diverges. The example only plots the shearable
     rod against both analytical curves, so this goes unnoticed upstream. A probe confirmed it: the same
     rod gives tip -0.0430 vs -0.0440 at dt = 0.02·dl and diverges at 0.07·dl. The check now reports
     the example's rod as a NOTE and runs its own near-unshearable rod at dt = 0.02·dl.
   - **Butterfly energy**: the sum of the rod's energy diagnostics (translational + rotational + shear +
     bending) oscillates by about 10 to 11%. The size does not change with dt (0.0075 vs 0.00075). I ran
     the same case with the paper-era pyelastica 0.1.0.post5 and got the same oscillation (12.7%), so
     this is how the diagnostic energies behave (they are evaluated at the staggered or deformed state),
     not a regression. The check is now: bounded oscillation below 20%, secular change below 5%.
   - **Continuum snake**: my threshold (0.1 m/s) was a guess. The 0.35 m snake moves at 0.028 m/s
     forward with the shipped optimized coefficients, and its lateral drift is about 10 times smaller.
     The threshold is now forward speed above 0.01 m/s and above 5×|lateral|.
   - Cantilever: the n = 100 run took 249 s. The default now uses n = 25 and 50 only (still checks that
     the error shrinks with resolution).
5. A separate run with `CASES=timoshenko,butterfly,snake,helical` passed 5/5. This included the full
   helical-buckling case (10.5 M steps, 437 s). Then the final default run passed (`[demo] RESULT: PASS`, 6.5 min, below).

## Result

Final default run (`docker run --rm --cpus=3 ...`, host load average 9.2 -> 13.3 on 16 cores, 6.5 min):

```
[demo] === 1/3 pytest (-n 3) ===
1772 passed, 1 skipped, 38 xfailed, 8 xpassed, 17 warnings in 35.87s
[demo] pytest exit code 0
[demo] === 2/3 physics validation ===
[validate] pyelastica 1.0.1 numba threads=3
[validate] speed_n50: PASS 32.3 us/step (30919 steps/s, 0.309x real time at dt=1e-5)
[validate] speed_n100: PASS 39.0 us/step (25665 steps/s, 0.257x real time at dt=1e-5)
[validate] timoshenko_shearable: PASS tip deflection sim=-0.06730 analytical(Timoshenko)=-0.06777 (tip err 0.70%, centerline rel-L2 0.73%), 238095 steps, wall 21.4s
[validate] NOTE example unshearable rod (dt=0.07*dl): tip x = 206.6 (finite=True) -> numerically unstable at this dt
[validate] timoshenko_unshearable_dt0.02dl: PASS tip deflection sim=-0.04301 analytical(Euler-Bernoulli)=-0.04400 (tip err 2.26%, centerline rel-L2 2.50%), 833333 steps, wall 42.9s
[validate] butterfly_energy: PASS E0=5.0466e+01 max |E-E0|/E0=10.41% (bounded oscillation), secular change 4.16% over 40.0s (5333 steps), wall 0.1s
[validate] cantilever_transversal_load: PASS n=25: L2=2.13e-03 Linf=1.31e-02 (59s), n=50: L2=6.23e-04 Linf=6.10e-03 (135s) (error decreases with resolution)
[validate] continuum_snake: PASS avg forward speed 0.0278 m/s, lateral -0.0024 m/s over 11 periods (snake length 0.35 m, period 2 s), wall 12.1s
[validate] SUMMARY 7/7 checks passed
[demo] === 3/3 paper control-case environments, random actions (no RL training) ===
[rl-env] pyelastica 0.1.0.post5 from /opt/paper-env/lib/python3.8/site-packages/elastica/__init__.py
[rl-env] Case1 (3D tracking of a randomly moving target): PASS ep0: 7142 control steps (49994 sim steps, t_sim=9.999s), obs dim 44, action dim 12, random-policy return -2303.35, wall 19.8s (395 us/sim step)
[rl-env] Case2 (reaching with orientation): PASS ep0: 1428 control steps (9996 sim steps, t_sim=1.999s), obs dim 52, action dim 18, random-policy return -144.10, wall 1.8s (180 us/sim step)
[rl-env] Case3 (structured obstacles, main text): PASS ep0: 3571 control steps (49994 sim steps, t_sim=4.999s), obs dim 160, action dim 2, random-policy return -6491.65, wall 21.9s (438 us/sim step)
[rl-env] Case4 (unstructured obstacle nest): PASS ep0: 3571 control steps (49994 sim steps, t_sim=4.999s), obs dim 220, action dim 4, random-policy return -5049.17, wall 33.3s (666 us/sim step)
[demo] RESULT: PASS
real	6m32.872s
```

Helical buckling (`-e FULL=1` or `-e CASES=helical`, separate run, host load about 9 to 10):

```
[validate] helical_buckling: PASS envelope RMS error vs analytical 0.049 (10500000 steps, wall 437s)
```

The saved envelope figure (`/out/HelicalBuckling_Envelope100.png`) matches the analytical localized-helix
envelope. The simulated dip at s = 50 is slightly narrower, the same qualitative agreement as in Gazzola
et al. 2018 (RSOS) and the paper.

Speed: 32-34 µs/step for a 50-element rod and 39-48 µs/step for a 100-element rod (two runs) with gravity, damping and a
clamp (PositionVerlet, numba, 3 threads), with host load about 9 to 13. In the paper-era environments, one
full random-action episode takes 17 to 33 s for about 50k simulation steps (Case1, Case3, Case4),
JIT compilation included.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/GazzolaLab__PyElastica.git
cd GazzolaLab__PyElastica
docker build --progress=plain -t osrr/gazzolalab__pyelastica:demo .
docker run --rm --cpus=3 --name osrr_pyelastica osrr/gazzolalab__pyelastica:demo        # about 7 min
# helical buckling as well (about 8 more minutes), keeping figures:
docker run --rm --cpus=3 --name osrr_pyelastica -e FULL=1 -e SKIP_PYTEST=1 -v $PWD/out:/out osrr/gazzolalab__pyelastica:demo
# only some physics checks:
docker run --rm --cpus=3 -e CASES=timoshenko,helical osrr/gazzolalab__pyelastica:demo python /opt/PyElastica/docker/validate_physics.py
# the paper's control environments, random actions only:
docker run --rm --cpus=3 osrr/gazzolalab__pyelastica:demo /opt/paper-env/bin/python /opt/PyElastica/docker/rl_envs_random.py --episodes 1
```

## Limitations / notes

- **RL benchmark not run.** Training TRPO/PPO/DDPG/TD3/SAC policies with stable-baselines (TF ≤ 1.15)
  takes 3 to 24 h per case and is out of scope, so the paper's learning curves and success rates are
  not reproduced. stable-baselines/TensorFlow are not installed. The environments use gym 0.26.2 only
  for `spaces`, with the old 4-tuple `step()` API that the env code implements itself. Random-policy
  returns are printed as a sanity check, not compared with the paper.
- The paper's environments need pyelastica 0.1.0.post5. They are not compatible with the current v1.0.1
  API, which is why there is a second Python 3.8 environment. The simulator validation runs on the
  current version (v1.0.1, repo HEAD 2626d91). The butterfly-energy comparison was also run on
  0.1.0.post5, with the same result.
- Upstream example issue: in `examples/TimoshenkoBeamCase/run_timoshenko.py` the "unshearable" rod
  diverges at the example's dt = 0.07·dl. A smaller dt (0.02·dl) gives Euler-Bernoulli agreement within
  2.3%.
- The butterfly "total energy" from the rod's diagnostic functions is not exactly conserved: it
  oscillates by about 11% and stays bounded, in both versions.
- CPU only (no GPU needed). All containers were run with `--cpus=3`, `NUMBA_NUM_THREADS=3`. Timings were
  taken with host load average about 9 to 11 on 16 cores.
