"""Physics validation of PyElastica against analytical / reference solutions (OSRR replication).

Runs the repository's own example scripts (unmodified, via runpy, headless) and checks the
results numerically:
  * Timoshenko beam (Gazzola et al. RSOS 2018, sec. 3.4.3; RAL paper Fig. 2-style validation):
    tip/centerline deflection of the shearable and unshearable rods vs the analytical solution.
  * Butterfly (free, undamped rod released from a bent configuration): total-energy conservation.
  * Cantilever under transversal tip load: error vs the 400-element reference (Tschisgale 2019).
  * Continuum snake (optimized gait coefficients shipped in the repo): average forward speed.
  * Helical buckling (only with FULL=1, 10.5M steps): envelope vs analytical solution.
  * Speed: wall time per time step for a single 100-element rod.
Prints one "[validate] <case>: PASS/FAIL ..." line per case and exits non-zero on any FAIL.
"""

import os
import runpy
import sys
import time
import contextlib
import io

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.show = lambda *a, **k: None  # headless

REPO = os.environ.get("REPO", "/opt/PyElastica")
OUT = os.environ.get("OUT", "/out")
FULL = os.environ.get("FULL", "0") == "1"
os.makedirs(OUT, exist_ok=True)
EX = os.path.join(REPO, "examples")
results = []


def report(case, ok, msg):
    results.append(ok)
    print(f"[validate] {case}: {'PASS' if ok else 'FAIL'} {msg}", flush=True)


def run_example(subdir, script, run_name="__main__"):
    d = os.path.join(EX, subdir)
    cwd = os.getcwd()
    sys.path.insert(0, d)
    os.chdir(OUT)  # figures land in OUT
    t0 = time.time()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            g = runpy.run_path(os.path.join(d, script), run_name=run_name)
    finally:
        os.chdir(cwd)
        sys.path.remove(d)
        plt.close("all")
    return g, time.time() - t0


# ---------------------------------------------------------------- Timoshenko beam
def timoshenko():
    g, wall = run_example("TimoshenkoBeamCase", "run_timoshenko.py")
    pp = runpy.run_path(os.path.join(EX, "TimoshenkoBeamCase", "timoshenko_postprocessing.py"))
    f = g["end_force"]
    rod = g["shearable_rod"]
    s_a, x_a = pp["analytical_shearable"](rod, f)
    s_n = rod.position_collection[2, :]
    x_n = rod.position_collection[0, :] - rod.position_collection[0, 0]
    x_ai = np.interp(s_n, s_a, x_a)
    rel_l2 = np.linalg.norm(x_n - x_ai) / np.linalg.norm(x_ai)
    tip_err = abs(x_n[-1] - x_a[-1]) / abs(x_a[-1])
    report(
        "timoshenko_shearable",
        rel_l2 < 0.05 and tip_err < 0.05,
        f"tip deflection sim={x_n[-1]:.5f} analytical(Timoshenko)={x_a[-1]:.5f} "
        f"(tip err {100*tip_err:.2f}%, centerline rel-L2 {100*rel_l2:.2f}%), "
        f"{g['total_steps']} steps, wall {wall:.1f}s",
    )
    # The example's second ("unshearable", G=E/0.3) rod uses the same dt=0.07*dl, which is above the
    # explicit stability limit for that shear stiffness: it diverges (upstream example issue; the example
    # only plots the shearable rod). Report it, but check Euler-Bernoulli with a stable dt below.
    ur = g["unshearable_rod"]
    print(f"[validate] NOTE example unshearable rod (dt=0.07*dl): tip x = {ur.position_collection[0, -1]:.4g} "
          f"(finite={np.isfinite(ur.position_collection).all()}) -> numerically unstable at this dt", flush=True)
    import elastica as ea

    class Sim(ea.BaseSystemCollection, ea.Constraints, ea.Forcing, ea.Damping):
        pass

    E, L, n, T = 1e6, 3.0, 100, 500.0
    sim = Sim()
    urod = ea.CosseratRod.straight_rod(n, np.zeros(3), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), L, 0.25, 5000,
                                       youngs_modulus=E, shear_modulus=E / (-0.7 + 1.0))
    sim.append(urod)
    dt = 0.02 * L / n
    sim.dampen(urod).using(ea.AnalyticalLinearDamper, damping_constant=g["nu"], time_step=dt)
    sim.constrain(urod).using(ea.OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,))
    sim.add_forcing_to(urod).using(ea.EndpointForces, 0.0 * f, f, ramp_up_time=T / 2.0)
    sim.finalize()
    ts = ea.PositionVerlet()
    t, N, t0 = 0.0, int(T / dt), time.time()
    for _ in range(N):
        t = ts.step(sim, t, dt)
    w2 = time.time() - t0
    s_a, x_a = pp["analytical_unshearable"](urod, f)
    s_n = urod.position_collection[2, :]
    x_n = urod.position_collection[0, :]
    x_ai = np.interp(s_n, s_a, x_a)
    rel_l2 = np.linalg.norm(x_n - x_ai) / np.linalg.norm(x_ai)
    tip_err = abs(x_n[-1] - x_a[-1]) / abs(x_a[-1])
    report(
        "timoshenko_unshearable_dt0.02dl",
        rel_l2 < 0.05 and tip_err < 0.05,
        f"tip deflection sim={x_n[-1]:.5f} analytical(Euler-Bernoulli)={x_a[-1]:.5f} "
        f"(tip err {100*tip_err:.2f}%, centerline rel-L2 {100*rel_l2:.2f}%), {N} steps, wall {w2:.1f}s",
    )
    return g, wall


# ---------------------------------------------------------------- Butterfly
def butterfly():
    g, wall = run_example("ButterflyCase", "run_butterfly.py")
    h = g["recorded_history"]
    E = np.array(h["te"]) + np.array(h["re"]) + np.array(h["se"]) + np.array(h["be"])
    drift = np.max(np.abs(E - E[0])) / abs(E[0])
    pot0 = h["se"][0] + h["be"][0]
    k = max(1, len(E) // 10)
    secular = abs(E[-k:].mean() - E[:k].mean()) / abs(E[0])
    # The sum of the rod's energy diagnostics is not the exact discrete invariant: it oscillates by ~11%
    # for this 4-element case, independently of dt and identically in pyelastica 0.1.0.post5 (checked).
    # Check that it stays bounded (no blow-up / secular growth).
    ok = drift < 0.2 and secular < 0.05 and pot0 > 0 and np.isfinite(E).all()
    report(
        "butterfly_energy",
        ok,
        f"E0={E[0]:.4e} max |E-E0|/E0={100*drift:.2f}% (bounded oscillation), secular change "
        f"{100*secular:.2f}% over {g['final_time']}s "
        f"({g['total_steps']} steps), wall {wall:.1f}s",
    )


# ---------------------------------------------------------------- Cantilever transversal load
def cantilever():
    g, _ = run_example("CantileverTransversalLoadCase", "cantilever_transversal_load.py", run_name="ct")
    sys.path.insert(0, os.path.join(EX, "CantileverTransversalLoadCase"))
    cwd = os.getcwd()
    os.chdir(os.path.join(EX, "CantileverTransversalLoadCase"))  # loads its json from cwd
    try:
        out = {}
        for n in (25, 50):
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                r = g["cantilever_subjected_to_a_transversal_load"](n)
            out[n] = (r["l2"], r["linf"], time.time() - t0)
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
    msg = ", ".join(f"n={n}: L2={v[0]:.2e} Linf={v[1]:.2e} ({v[2]:.0f}s)" for n, v in out.items())
    ok = out[50][1] < out[25][1] and out[50][1] < 1e-2
    report("cantilever_transversal_load", ok, msg + " (error decreases with resolution)")


# ---------------------------------------------------------------- Continuum snake
def snake():
    d = os.path.join(EX, "ContinuumSnakeCase")
    g, _ = run_example("ContinuumSnakeCase", "run-continuum-snake.py", run_name="snake")
    coeff = np.genfromtxt(os.path.join(d, "optimized_coefficients.txt"), delimiter=",")
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        fwd, lat, pp = g["run_snake"](coeff, False, False, False, False)
    wall = time.time() - t0
    x = np.array(pp["center_of_mass"])
    ok = fwd > 0.01 and fwd > 5 * abs(lat) and np.isfinite(x).all()
    report(
        "continuum_snake",
        ok,
        f"avg forward speed {fwd:.4f} m/s, lateral {lat:.4f} m/s over 11 periods "
        f"(snake length 0.35 m, period 2 s), wall {wall:.1f}s",
    )


# ---------------------------------------------------------------- Helical buckling (FULL only)
def helical():
    g, wall = run_example("HelicalBucklingCase", "helicalbuckling.py")
    pp = runpy.run_path(os.path.join(EX, "HelicalBucklingCase", "helicalbuckling_postprocessing.py"))
    rod = g["shearable_rod"]
    L = np.sum(rod.rest_lengths)
    s_a, e_a = pp["analytical_solution"](L)
    s_n, e_n = pp["envelope"](rod.position_collection.copy())
    e_ai = np.interp(s_n, s_a, e_a)
    err = np.sqrt(np.mean((e_n - e_ai) ** 2))
    ok = err < 0.1
    report("helical_buckling", ok, f"envelope RMS error vs analytical {err:.3f} ({g['total_steps']} steps, wall {wall:.0f}s)")


# ---------------------------------------------------------------- Speed
def speed():
    import elastica as ea

    class Sim(ea.BaseSystemCollection, ea.Constraints, ea.Forcing, ea.Damping):
        pass

    for n in (50, 100):
        sim = Sim()
        rod = ea.CosseratRod.straight_rod(n, np.zeros(3), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]),
                                          1.0, 0.025, 1000, youngs_modulus=1e6, shear_modulus=1e6 / 3)
        sim.append(rod)
        dt = 1e-5
        sim.dampen(rod).using(ea.AnalyticalLinearDamper, damping_constant=0.1, time_step=dt)
        sim.constrain(rod).using(ea.OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,))
        sim.add_forcing_to(rod).using(ea.GravityForces, acc_gravity=np.array([-9.81, 0, 0]))
        sim.finalize()
        ts = ea.PositionVerlet()
        t = 0.0
        for _ in range(2000):  # warm-up / JIT
            t = ts.step(sim, t, dt)
        N = 20000
        t0 = time.time()
        for _ in range(N):
            t = ts.step(sim, t, dt)
        w = time.time() - t0
        report(f"speed_n{n}", np.isfinite(rod.position_collection).all(),
               f"{1e6*w/N:.1f} us/step ({N/w:.0f} steps/s, {N*dt/w:.3f}x real time at dt=1e-5)")


if __name__ == "__main__":
    from elastica.version import VERSION

    print(f"[validate] pyelastica {VERSION} "
          f"numba threads={os.environ.get('NUMBA_NUM_THREADS')}", flush=True)
    fns = dict(speed=speed, timoshenko=timoshenko, butterfly=butterfly, cantilever=cantilever, snake=snake,
               helical=helical)
    sel = os.environ.get("CASES", "speed,timoshenko,butterfly,cantilever,snake" + (",helical" if FULL else ""))
    for fn in [fns[c] for c in sel.split(",") if c]:
        try:
            fn()
        except Exception as e:  # noqa
            import traceback

            traceback.print_exc()
            report(fn.__name__, False, f"exception {e!r}")
    n_ok = sum(results)
    print(f"[validate] SUMMARY {n_ok}/{len(results)} checks passed", flush=True)
    sys.exit(0 if all(results) else 1)
