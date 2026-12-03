# FOWFSim
Low-fidelity steady-state floating offshore wind farm model by using FLORIS and Moorpy

## Install

```bash
pip install -e .
```

## Usage

```python
import fowfsim

sim = fowfsim.build_fowfsim(layout_x=[5.0, 630.0], layout_y=[0.0, 0.0],
                           wind_speed=8.0, wind_direction=270.0)
```

See [`example.py`](example.py) for a full walkthrough (greedy vs. yawed, platform offsets, wake plot).

By default the mooring response comes from the precomputed NREL 5MW lookup table
(`fowfsim/data/NREL5MW_Mooring_Table.npz`). Pass `moor_model="moorpy"` to solve with
MoorPy directly.

The table is interpolated with a C² bicubic spline that passes through every MoorPy
node, so the force-to-offset map and its gradients are smooth. Off the nodes it is
also closer to MoorPy than bilinear: about 0.07 m vs 0.17 m mean error over 150
off-node checks. Pass `moor_interp="linear"` to `build_fowfsim`, or `method="linear"`
to `LookupMooring`, for the previous bilinear interpolation, which has slope jumps at
the grid lines.

To regenerate the table:

```bash
python -m fowfsim.mooring_table
```

## Solver and speed

Each `take_step` solves the coupled wake / mooring fixed point with Anderson
acceleration (one FLORIS run per pass, typically 2–4 passes). The settings live in
`sim.solver_options` (`method="anderson"` or `"relaxation"`, `tol` in m, `max_iter`, …),
and `sim.last_solve` holds `(converged, residual, iterations)` for the last step.

`build_fowfsim(..., fast_relayout=True)` also skips FLORIS's full model rebuild when
turbines move. It gives identical FLORIS outputs and roughly a further 2–3x speedup, but
it relies on private FLORIS internals (checked with FLORIS 4.6–4.7), so it is off by
default.

Benchmarks (solver timing against the original implementation, commit `0706b6b`, and
the comparison with FOWFSim-Dyn) are kept locally in `benchmarks/`, which is not part of
the repository; their results are recorded in `benchmarks/log.md`.

## Layout

```
fowfsim/
  builder.py        build_fowfsim, rated power
  simulator.py      FOWFSim, FlorisFOWFSim, MoorPyMooring, LookupMooring
  mooring_table.py  mooring lookup table generator
  inputs/           FLORIS config, sim_cfg.YAML, turbine files
  data/             NREL5MW_Mooring_Table.npz
```
