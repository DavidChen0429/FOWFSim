"""Generate the static FOWT mooring lookup table.

The table maps the aerodynamic thrust force (fx, fy) [N] acting on one FOWT to
the quasi-static platform displacement (dx, dy) [m] relative to its neutral
position. It is used by `build_fowfsim(moor_model="lookup")` to replace
repeated MoorPy solves.

Run:
    python -m fowfsim.mooring_table
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from .builder import MOORING_TABLE as DEFAULT_OUTPUT
from .builder import SIM_CONFIG
from .simulator import (
    MOORING_TABLE_INTERP_METHODS,
    MoorPyMooring,
    make_table_interpolator,
)

FORCE_MIN = -5.0e6
FORCE_MAX = 5.0e6
N_GRID = 101
GRID_POWER = 3.0
SMALL_FORCE = 1e1


def load_mooring_options():
    with open(SIM_CONFIG, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg["mooring_options"]


def make_force_grid(n_grid, force_min, force_max, grid_power):
    """Signed power-law grid: dense near zero, coarse at large forces."""
    if not np.isclose(force_min, -force_max):
        return np.linspace(force_min, force_max, n_grid)
    u = np.linspace(-1.0, 1.0, n_grid)
    return np.sign(u) * (np.abs(u) ** grid_power) * force_max


def build_table(mooring_options, n_grid, force_min, force_max, grid_power):
    ms = MoorPyMooring(mooring_options)

    fx_grid = make_force_grid(n_grid, force_min, force_max, grid_power)
    fy_grid = make_force_grid(n_grid, force_min, force_max, grid_power)
    dx = np.empty((n_grid, n_grid))
    dy = np.empty((n_grid, n_grid))

    total = n_grid * n_grid
    count = 0
    t0 = time.perf_counter()

    for i, fx in enumerate(fx_grid):
        for j, fy in enumerate(fy_grid):
            if np.hypot(fx, fy) < SMALL_FORCE:
                dx[i, j] = 0.0
                dy[i, j] = 0.0
            else:
                repos_xy, _ = ms.solve(np.array([[fx, fy]]))
                dx[i, j] = repos_xy[0, 0]
                dy[i, j] = repos_xy[1, 0]
            count += 1

        elapsed = time.perf_counter() - t0
        rate = count / elapsed if elapsed > 0.0 else 0.0
        eta = (total - count) / rate if rate > 0.0 else float("inf")
        print(
            f"row {i + 1:3d}/{n_grid}  {count:6d}/{total} points  "
            f"{elapsed:7.1f} s elapsed  ETA {eta / 60:6.1f} min",
            flush=True,
        )

    return fx_grid, fy_grid, dx, dy, ms


def validate_table(ms, fx_grid, fy_grid, dx, dy, n_samples=20, seed=0):
    """Compare each table interpolation against MoorPy at random forces.

    Returns {method: errors [m]} for every method in MOORING_TABLE_INTERP_METHODS.
    """
    rng = np.random.default_rng(seed)
    fx = rng.uniform(fx_grid[0], fx_grid[-1], n_samples)
    fy = rng.uniform(fy_grid[0], fy_grid[-1], n_samples)
    points = np.column_stack([fx, fy])

    ref = np.array([ms.solve(np.array([p]))[0][:, 0] for p in points])

    errors = {}
    for method in MOORING_TABLE_INTERP_METHODS:
        table_dx = make_table_interpolator(fx_grid, fy_grid, dx, method)(points)
        table_dy = make_table_interpolator(fx_grid, fy_grid, dy, method)(points)
        err = np.hypot(table_dx - ref[:, 0], table_dy - ref[:, 1])
        errors[method] = err
        print(
            f"validation ({n_samples} random forces, {method}): "
            f"mean error = {err.mean():.6f} m, "
            f"max error = {err.max():.6f} m",
            flush=True,
        )
    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Generate the static FOWT mooring lookup table."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-grid", type=int, default=N_GRID)
    parser.add_argument("--force-min", type=float, default=FORCE_MIN)
    parser.add_argument("--force-max", type=float, default=FORCE_MAX)
    parser.add_argument("--grid-power", type=float, default=GRID_POWER)
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()

    mooring_options = load_mooring_options()
    print(
        f"grid = {args.n_grid} x {args.n_grid} over "
        f"[{args.force_min:.1e}, {args.force_max:.1e}] N "
        f"(power-law spacing, power={args.grid_power})",
        flush=True,
    )

    t0 = time.perf_counter()
    fx_grid, fy_grid, dx, dy, ms = build_table(
        mooring_options,
        args.n_grid,
        args.force_min,
        args.force_max,
        args.grid_power,
    )
    elapsed = time.perf_counter() - t0
    print(f"table generation finished in {elapsed / 60:.1f} min", flush=True)

    if not args.skip_validation:
        validate_table(ms, fx_grid, fy_grid, dx, dy)

    output = Path(args.output)
    np.savez_compressed(
        output,
        fx=fx_grid,
        fy=fy_grid,
        dx=dx,
        dy=dy,
        force_min=args.force_min,
        force_max=args.force_max,
        n_grid=args.n_grid,
        grid_power=args.grid_power,
        mooring_options=json.dumps(mooring_options, sort_keys=True),
    )
    print(f"saved -> {output}", flush=True)


if __name__ == "__main__":
    main()
