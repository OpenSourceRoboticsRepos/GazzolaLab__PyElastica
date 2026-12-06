"""Step the four control-case environments of the RAL 2021 paper with random actions (no training).

Environments come from GazzolaLab/Elastica-RL-control (Case1..Case4/set_environment.py), run with
pyelastica==0.1.0.post5 (the version pinned in that repo's requirements.txt). Constructor arguments
are copied from each case's logging_bio_args*.py (TRAIN=True settings). Stable-baselines/TensorFlow
are NOT installed: only reset()/step() with uniformly random actions are exercised.

Usage: python rl_envs_random.py [--episodes 1] [--max_steps N]
Prints one "[rl-env] <case>: PASS/FAIL ..." line per case.
"""

import argparse
import os
import sys
import time
import importlib
import tempfile

import numpy as np

RL = os.environ.get("RL_REPO", "/opt/Elastica-RL-control")
inf = float("inf")

COMMON = dict(alpha=75, beta=75, target_v=0.5, boundary=[-0.6, 0.6, 0.3, 0.9, -0.6, 0.6], E=1e7, NU=30,
              COLLECT_DATA_FOR_POSTPROCESSING=False)
CASES = {
    "Case1 (3D tracking of a randomly moving target)": (
        "Case1",
        dict(final_time=10, num_steps_per_update=7, number_of_control_points=6, mode=4,
             target_position=[-0.4, 0.6, 0.2], sim_dt=2.0e-4, n_elem=20, num_obstacles=0, dim=3.0,
             max_rate_of_change_of_activation=inf),
    ),
    "Case2 (reaching with orientation)": (
        "Case2",
        dict(final_time=2, num_steps_per_update=7, number_of_control_points=6, mode=2,
             target_position=[-0.4, 0.6, 0.2], sim_dt=2.0e-4, n_elem=20, dim=3.5,
             max_rate_of_change_of_activation=inf),
    ),
    "Case3 (structured obstacles, main text)": (
        "Case3/ReacherSoft_Case3_main-text",
        dict(final_time=5.0, num_steps_per_update=14, number_of_control_points=2, mode=1,
             target_position=[-0.8, 0.5, 0.15], sim_dt=1e-4, n_elem=50, num_obstacles=8,
             COLLECT_CONTROL_POINTS_DATA=False),
    ),
    "Case4 (unstructured obstacle nest)": (
        "Case4",
        dict(final_time=5, num_steps_per_update=14, number_of_control_points=2, mode=1,
             target_position=[-0.8, 0.5, 0.35], sim_dt=1e-4, n_elem=50, num_obstacles=12,
             GENERATE_NEW_OBSTACLES=True),
    ),
}


def load_env_class(case_dir):
    d = os.path.join(RL, case_dir)
    for m in [m for m in list(sys.modules) if m in ("set_environment", "post_processing")
              or m.startswith("MuscleTorquesWithBspline")]:
        del sys.modules[m]
    sys.path.insert(0, d)
    try:
        return importlib.import_module("set_environment").Environment
    finally:
        sys.path.remove(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0, help="0 = full episode")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import elastica

    print(f"[rl-env] pyelastica {getattr(elastica, '__version__', '0.1.0.post5')} from {elastica.__file__}", flush=True)
    work = tempfile.mkdtemp(prefix="rlenv_")
    os.chdir(work)  # Case4 writes data/<obstacles>.npz into cwd
    all_ok = True
    for name, (case_dir, kw) in CASES.items():
        np.random.seed(a.seed)
        try:
            Env = load_env_class(case_dir)
            env = Env(**{**COMMON, **kw})
            env.action_space.seed(a.seed)
            for ep in range(a.episodes):
                t0 = time.time()
                obs = env.reset()
                n, ret, done, nan = 0, 0.0, False, False
                info = {}
                while not done:
                    act = env.action_space.sample()
                    obs, r, done, info = env.step(act)
                    ret += float(r)
                    n += 1
                    if not np.all(np.isfinite(obs)):
                        nan = True
                    if a.max_steps and n >= a.max_steps:
                        break
                wall = time.time() - t0
                sim_t = info.get("ctime", float("nan"))
                sim_steps = n * kw["num_steps_per_update"]
                ok = n > 0 and not nan and obs.shape == env.observation_space.shape
                all_ok &= ok
                print(f"[rl-env] {name}: {'PASS' if ok else 'FAIL'} ep{ep}: {n} control steps "
                      f"({sim_steps} sim steps, t_sim={sim_t:.3f}s), obs dim {obs.shape[0]}, "
                      f"action dim {env.action_space.shape[0]}, random-policy return {ret:.2f}, "
                      f"wall {wall:.1f}s ({1e6*wall/max(sim_steps,1):.0f} us/sim step)", flush=True)
        except Exception as e:  # noqa
            import traceback

            traceback.print_exc()
            all_ok = False
            print(f"[rl-env] {name}: FAIL exception {e!r}", flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
