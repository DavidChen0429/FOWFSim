"""Timing and equivalence harness for the FOWFSim quasi-static solver.

Runs the pre-speedup simulator (loaded straight from git, commit OLD_REF) side
by side with the working-tree `fowfsim` package on the same cases, and reports:

  profile   where take_step time goes (FLORIS set / run, mooring, other)
  equiv     layout / power differences against reference solutions
  robust    cold vs warm start, non-convergence warnings
  fast      fast_relayout vs FlorisModel.set() equivalence
  speedup   old vs new time per step and build time, with speedup factors

Steady-state only (FLORIS + MoorPy / lookup table); no FAST.Farm.

    python benchmarks/benchmark_solver.py                      # everything
    python benchmarks/benchmark_solver.py --sections profile   # baseline only
"""

import argparse
import inspect
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from floris import FlorisModel

REPO = Path(__file__).resolve().parents[1]
OLD_REF = "0706b6b"

sys.path.insert(0, str(REPO))
import fowfsim  # noqa: E402
from fowfsim import simulator as new_simulator  # noqa: E402

FLORIS_FILE = REPO / "fowfsim" / "inputs" / "gch_floating.yaml"
SIM_CONFIG = REPO / "fowfsim" / "inputs" / "sim_cfg.YAML"
TABLE = REPO / "fowfsim" / "data" / "NREL5MW_Mooring_Table.npz"

LAYOUTS = {
    "1x2": ([0.0, 630.0], [0.0, 0.0]),
    "1x3": ([0.0, 630.0, 1260.0], [0.0, 0.0, 0.0]),
}
WINDS = [(6.0, 270.0), (8.0, 270.0), (10.0, 270.0), (11.0, 265.0), (13.0, 275.0)]
YAWS = {
    "1x2": [[0.0, 0.0], [25.0, 0.0], [-20.0, 10.0]],
    "1x3": [[0.0, 0.0, 0.0], [25.0, 15.0, 0.0], [-20.0, 10.0, -5.0]],
}


# ---------------------------------------------------------------------------
# Old code, loaded from git as a separate package `fowfsim_old`
# ---------------------------------------------------------------------------

def load_old_package(ref=OLD_REF):
    tmp = Path(tempfile.mkdtemp(prefix="fowfsim_old_"))
    pkg = tmp / "fowfsim_old"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for name in ("simulator.py", "builder.py"):
        src = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{ref}:fowfsim/{name}"],
            capture_output=True, text=True, check=True,
        ).stdout
        (pkg / name).write_text(src)
    sys.path.insert(0, str(tmp))
    import fowfsim_old.builder as old_builder
    import fowfsim_old.simulator as old_simulator
    return tmp, old_builder, old_simulator


# ---------------------------------------------------------------------------
# Instrumentation: count and time FLORIS calls and mooring solves
# ---------------------------------------------------------------------------

class Stats:
    def __init__(self):
        self.n = defaultdict(int)
        self.t = defaultdict(float)

    def reset(self):
        self.n.clear()
        self.t.clear()


STATS = Stats()


def _wrap(cls, name, key):
    orig = getattr(cls, name)
    if getattr(orig, "_bench_wrapped", False):
        return

    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            STATS.n[key] += 1
            STATS.t[key] += time.perf_counter() - t0

    wrapper._bench_wrapped = True
    setattr(cls, name, wrapper)


def instrument(*mooring_classes):
    _wrap(FlorisModel, "set", "set")
    _wrap(FlorisModel, "run", "run")
    _wrap(FlorisModel, "run_no_wake", "run_no_wake")
    for cls in mooring_classes:
        _wrap(cls, "solve", "moor")


# ---------------------------------------------------------------------------
# Building and stepping
# ---------------------------------------------------------------------------

def build(version, backend, layout_key, old_builder, wind=WINDS[0], **solver):
    lx, ly = LAYOUTS[layout_key]
    ws, wd = wind
    builder = old_builder.build_fowfsim if version == "old" else fowfsim.build_fowfsim
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        sim = builder(
            layout_x=lx, layout_y=ly, wind_speed=ws, wind_direction=wd,
            floris_file=FLORIS_FILE, sim_config=SIM_CONFIG,
            moor_model=backend, moor_table_path=TABLE,
        )
        t_build = time.perf_counter() - t0
    if solver:
        if not hasattr(sim, "solver_options"):
            raise RuntimeError(f"{version} simulator has no solver_options")
        sim.solver_options.update(solver)
        sim.reset_simulator(wind_direction=wd, wind_speed=ws)
    return sim, t_build


def run_sequence(sim, layout_key, warm_start=True):
    """reset per wind, then one take_step per yaw vector; returns step records."""
    records = []
    for ws, wd in WINDS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim.reset_simulator(wind_direction=wd, wind_speed=ws)
        for yaw in YAWS[layout_key]:
            STATS.reset()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                sim.take_step(np.asarray(yaw, dtype=float), warm_start=warm_start)
                dt = time.perf_counter() - t0
            records.append(dict(
                wind=(ws, wd), yaw=tuple(yaw), time=dt,
                n_set=STATS.n["set"], n_run=STATS.n["run"],
                t_set=STATS.t["set"], t_run=STATS.t["run"], t_moor=STATS.t["moor"],
                layout=np.array(sim.repositioned_layout, dtype=float),
                power=float(np.sum(sim.get_powers())),
                nonconv=sum("did not converge" in str(w.message) for w in caught),
            ))
    return records


def timed_sequence(sim, layout_key, repeats, warm_start=True):
    """repeat the sequence; keep the last records, per-step median times."""
    run_sequence(sim, layout_key, warm_start)  # warm-up (imports, caches)
    times = []
    for _ in range(repeats):
        recs = run_sequence(sim, layout_key, warm_start)
        times.append([r["time"] for r in recs])
    med = np.median(np.array(times), axis=0)
    for r, t in zip(recs, med):
        r["time"] = float(t)
    return recs


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def fmt_ms(s):
    return f"{1e3 * s:8.1f}"


def section_profile(old_builder, out, repeats):
    out("## Profile: where `take_step` time goes (old code)\n")
    out("| layout | backend | ms/step | set() ms | run() ms | mooring ms | other ms "
        "| set()/step | run()/step |")
    out("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for layout_key in LAYOUTS:
        for backend in ("moorpy", "lookup"):
            sim, _ = build("old", backend, layout_key, old_builder)
            run_sequence(sim, layout_key)  # warm-up
            # all columns from the same pass, so the split adds up
            recs = run_sequence(sim, layout_key)
            t = np.mean([r["time"] for r in recs])
            ts = np.mean([r["t_set"] for r in recs])
            tr = np.mean([r["t_run"] for r in recs])
            tm = np.mean([r["t_moor"] for r in recs])
            ns = np.mean([r["n_set"] for r in recs])
            nr = np.mean([r["n_run"] for r in recs])
            out(f"| {layout_key} | {backend} | {fmt_ms(t)} | {fmt_ms(ts)} | {fmt_ms(tr)} "
                f"| {fmt_ms(tm)} | {fmt_ms(t - ts - tr - tm)} | {ns:.1f} | {nr:.1f} |")
    out("")


def _diff(recs, ref):
    dlay = max(np.max(np.abs(a["layout"] - b["layout"])) for a, b in zip(recs, ref))
    dpow = max(abs(a["power"] / b["power"] - 1) * 100 for a, b in zip(recs, ref))
    return dlay, dpow


def section_equiv(old_builder, out):
    has_new = "method" in inspect.signature(
        new_simulator.FlorisFOWFSim.solve_repositioning).parameters
    out("## Equivalence\n")
    out("Reference A = old code + MoorPy (the previous answers). "
        "Reference B = new Anderson + MoorPy at tol = 1e-3 (tight solution). "
        f"{len(WINDS)} winds x 3 yaw vectors per layout; max over all steps.\n")
    out("| layout | variant | max dlayout vs A (m) | max dP vs A (%) "
        "| max dlayout vs B (m) | max dP vs B (%) | run()/step | ms/step | non-conv |")
    out("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for layout_key in LAYOUTS:
        variants = [
            ("old relaxation + MoorPy", "old", "moorpy", {}),
            ("old relaxation + lookup", "old", "lookup", {}),
        ]
        if has_new:
            variants += [
                ("new relaxation + lookup", "new", "lookup", {"method": "relaxation"}),
                ("new Anderson + MoorPy", "new", "moorpy", {}),
                ("new Anderson + lookup (default)", "new", "lookup", {}),
            ]
        results = {}
        for label, version, backend, solver in variants:
            sim, _ = build(version, backend, layout_key, old_builder, **solver)
            results[label] = run_sequence(sim, layout_key)
        ref_a = results["old relaxation + MoorPy"]
        ref_b = None
        if has_new:
            sim, _ = build("new", "moorpy", layout_key, old_builder, tol=1e-3, max_iter=100)
            ref_b = run_sequence(sim, layout_key)
        for label, recs in results.items():
            da, pa = _diff(recs, ref_a)
            db, pb = _diff(recs, ref_b) if ref_b else (np.nan, np.nan)
            out(f"| {layout_key} | {label} | {da:.4f} | {pa:.4f} | {db:.4f} | {pb:.4f} "
                f"| {np.mean([r['n_run'] for r in recs]):.1f} "
                f"| {fmt_ms(np.mean([r['time'] for r in recs]))} "
                f"| {sum(r['nonconv'] for r in recs)} |")
    out("")


def section_robust(old_builder, out):
    out("## Robustness: cold start (neutral layout) vs warm start (`warm_layout`)\n")
    out("| layout | version | start | run()/step mean | run()/step max | non-conv "
        "| max dlayout cold vs warm (m) |")
    out("|---|---|---|---:|---:|---:|---:|")
    for layout_key in LAYOUTS:
        for version in ("old", "new"):
            sim, _ = build(version, "lookup", layout_key, old_builder)
            cold = run_sequence(sim, layout_key, warm_start=False)
            warm = run_sequence(sim, layout_key, warm_start=True)
            dl, _ = _diff(cold, warm)
            for name, recs in (("cold", cold), ("warm", warm)):
                runs = [r["n_run"] for r in recs]
                out(f"| {layout_key} | {version} | {name} | {np.mean(runs):.1f} | {max(runs)} "
                    f"| {sum(r['nonconv'] for r in recs)} | {dl:.4f} |")
    out("")


def section_fast(out, n_trials=40, seed=0):
    """fast_relayout vs FlorisModel.set(): same FLORIS outputs after run()."""
    out("## `fast_relayout` vs `FlorisModel.set()`\n")
    out(f"{n_trials} random layouts / yaws per case, alternating with the same "
        "updates through `set()`; max abs difference of FLORIS outputs after `run()`.\n")
    out("| case | turbine velocities (m/s) | thrust coeff. | powers (W) |")
    out("|---|---:|---:|---:|")
    rng = np.random.default_rng(seed)
    cases = [
        ("1x3, 270 deg", [0.0, 630.0, 1260.0], [0.0, 0.0, 0.0], 270.0, None),
        ("2x2, 250 deg, order changes", [0.0, 630.0, 0.0, 630.0],
         [0.0, 0.0, 400.0, 400.0], 250.0, None),
        ("1x3, T1 disabled", [0.0, 630.0, 1260.0], [0.0, 0.0, 0.0], 270.0,
         [False, True, False]),
    ]
    for label, lx, ly, wd, disabled in cases:
        lx, ly = np.array(lx), np.array(ly)
        n = lx.size
        sims = []
        for fast in (False, True):
            sim = fowfsim.build_fowfsim(lx, ly, wind_speed=9.0, wind_direction=wd,
                                        fast_relayout=fast)
            if disabled is not None:
                sim.reset_simulator(available_turbines=~np.array(disabled),
                                    wind_direction=wd, wind_speed=9.0)
            sims.append(sim)
        dv = dct = dp = 0.0
        for _ in range(n_trials):
            jitter = rng.uniform(-150.0, 150.0, size=(2, n))
            yaw = rng.uniform(-30.0, 30.0, size=(1, n))
            outs = []
            for sim in sims:
                sim._set_layout_and_yaws(lx + jitter[0], ly + jitter[1], yaw)
                sim.fmodel.run()
                outs.append((sim.fmodel.turbine_average_velocities,
                             sim.fmodel.get_turbine_thrust_coefficients(),
                             sim.fmodel.get_turbine_powers()))
            (v0, c0, p0), (v1, c1, p1) = outs
            dv = max(dv, np.max(np.abs(v0 - v1)))
            dct = max(dct, np.max(np.abs(c0 - c1)))
            dp = max(dp, np.max(np.abs(p0 - p1)))
        out(f"| {label} | {dv:.2e} | {dct:.2e} | {dp:.2e} |")
    out("")


def section_speedup(old_builder, out, repeats):
    out("## Speedup: old vs new\n")
    out(f"Per-step time is the median over {repeats} repeats of "
        f"{len(WINDS)} winds x 3 yaw vectors (after one warm-up pass), averaged over steps. "
        "Build time is one `build_fowfsim` call (includes the greedy reset step).\n")
    has_fast = "fast_relayout" in inspect.signature(fowfsim.build_fowfsim).parameters
    out("`new` is the new default (Anderson, `fast_relayout` off); `new+fast` also "
        "turns on `fast_relayout=True`. set/run per step counts `FlorisModel.set()` "
        "and `run()` calls (the fast path replaces `set()`, so it shows 0).\n")
    out("| layout | backend | old ms/step | new ms/step | speedup | new+fast ms/step "
        "| speedup | old set/run per step | new set/run per step | old build ms "
        "| new build ms | build speedup |")
    out("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    summary = []
    variants = [("old", "old", {}), ("new", "new", {})]
    if has_fast:
        variants.append(("fast", "new", {"fast_relayout": True}))
    for layout_key in LAYOUTS:
        for backend in ("moorpy", "lookup"):
            row = {}
            for name, version, attrs in variants:
                builds = [build(version, backend, layout_key, old_builder) for _ in range(3)]
                sim = builds[-1][0]
                for k, v in attrs.items():
                    setattr(sim, k, v)
                t_build = float(np.median([b[1] for b in builds]))
                recs = timed_sequence(sim, layout_key, repeats)
                row[name] = dict(
                    t=float(np.mean([r["time"] for r in recs])),
                    ns=float(np.mean([r["n_set"] for r in recs])),
                    nr=float(np.mean([r["n_run"] for r in recs])),
                    tb=t_build,
                )
            o, n = row["old"], row["new"]
            f = row.get("fast", dict(t=np.nan))
            out(f"| {layout_key} | {backend} | {fmt_ms(o['t'])} | {fmt_ms(n['t'])} "
                f"| **{o['t'] / n['t']:.1f}x** | {fmt_ms(f['t'])} | **{o['t'] / f['t']:.1f}x** "
                f"| {o['ns']:.1f} / {o['nr']:.1f} | {n['ns']:.1f} / {n['nr']:.1f} "
                f"| {fmt_ms(o['tb'])} | {fmt_ms(n['tb'])} | {o['tb'] / n['tb']:.1f}x |")
            summary.append(
                f"- {backend}, {layout_key}: {1e3 * o['t']:.1f} ms -> {1e3 * n['t']:.1f} ms "
                f"per step ({o['t'] / n['t']:.1f}x); with fast_relayout "
                f"{1e3 * f['t']:.1f} ms ({o['t'] / f['t']:.1f}x)"
            )
    out("")
    out("Summary:\n")
    for line in summary:
        out(line)
    out("")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sections", default="profile,equiv,robust,fast,speedup")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None,
                        help="also write the markdown report to this file")
    args = parser.parse_args()
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]

    tmp, old_builder, old_simulator = load_old_package()
    instrument(
        old_simulator.MoorPyMooring, old_builder.LookupMooring,
        new_simulator.MoorPyMooring,
        getattr(new_simulator, "LookupMooring", fowfsim.LookupMooring),
    )

    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out("# FOWFSim solver benchmark\n")
    out(f"old = git {OLD_REF}, new = working tree; numpy {np.__version__}; "
        f"python {sys.version.split()[0]}\n")
    try:
        t0 = time.perf_counter()
        if "profile" in sections:
            section_profile(old_builder, out, args.repeats)
        if "equiv" in sections:
            section_equiv(old_builder, out)
        if "robust" in sections:
            section_robust(old_builder, out)
        if "fast" in sections:
            section_fast(out)
        if "speedup" in sections:
            section_speedup(old_builder, out, args.repeats)
        out(f"_total benchmark time: {time.perf_counter() - t0:.1f} s_")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if args.output is not None:
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nreport written to {args.output}")


if __name__ == "__main__":
    main()
