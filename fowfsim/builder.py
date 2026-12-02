"""FOWF simulator construction.

This module owns all simulator-side setup (paths, FLORIS + MoorPy, rated power)
so that callers only need `build_fowfsim(layout_x, layout_y, ...)`.
"""

from pathlib import Path

import numpy as np
from floris import FlorisModel

from .simulator import (
    AVAILABLE_MOORING_MODELS,
    DEFAULT_MOORING_TABLE,
    FlorisFOWFSim,
    LookupMooring,  # noqa: F401  (re-exported, previously defined here)
)

PACKAGE_DIR = Path(__file__).resolve().parent
INPUTS_DIR = PACKAGE_DIR / "inputs"
DATA_DIR = PACKAGE_DIR / "data"

FLORIS_FILE = INPUTS_DIR / "gch_floating.yaml"
SIM_CONFIG = INPUTS_DIR / "sim_cfg.YAML"
MOORING_TABLE = DEFAULT_MOORING_TABLE

DEFAULT_LAYOUT_X = (5.0, 630.0)
DEFAULT_LAYOUT_Y = (0.0, 0.0)


def build_fowfsim(
    layout_x=None,
    layout_y=None,
    wind_speed=8.0,
    wind_direction=270.0,
    available_turbines=None,
    floris_file=None,
    sim_config=None,
    moor_model="lookup",
    moor_table_path=None,
    fast_relayout=False,
    moor_interp="cubic",
):
    """Build the FLORIS + MoorPy quasi-static FOWF simulator from turbine positions.

    `fast_relayout=True` opts into a partial FLORIS rebuild when turbines move
    (faster, but relies on private FLORIS internals).
    `moor_interp` sets the mooring lookup table interpolation: "cubic" (default,
    C2 bicubic spline) or "linear" (bilinear).
    """
    if layout_x is None or layout_y is None:
        raise ValueError("layout_x and layout_y are required")

    layout_x = np.asarray(layout_x, dtype=float)
    layout_y = np.asarray(layout_y, dtype=float)

    if layout_x.ndim != 1 or layout_y.ndim != 1:
        raise ValueError("layout_x and layout_y must be 1D sequences")
    if layout_x.size == 0:
        raise ValueError("layout_x and layout_y must not be empty")
    if layout_x.size != layout_y.size:
        raise ValueError("layout_x and layout_y must have the same length")
    if not np.all(np.isfinite(layout_x)) or not np.all(np.isfinite(layout_y)):
        raise ValueError("layout_x and layout_y must contain finite numbers")

    neutral_positions = np.vstack([layout_x, layout_y])

    if moor_model not in AVAILABLE_MOORING_MODELS:
        raise ValueError(f"Unknown moor_model: {moor_model!r}")
    table_path = None
    if moor_model == "lookup":
        table_path = (
            Path(moor_table_path) if moor_table_path is not None else MOORING_TABLE
        )
        if not table_path.exists():
            raise FileNotFoundError(
                f"Mooring lookup table not found: {table_path}. "
                "Run `python -m fowfsim.mooring_table` first."
            )

    fmodel = FlorisModel(str(floris_file or FLORIS_FILE))
    sim = FlorisFOWFSim(
        neutral_positions,
        "FLORIS",
        moor_model,
        str(sim_config or SIM_CONFIG),
        fmodel,
        moor_table_path=table_path,
        fast_relayout=fast_relayout,
        moor_interp=moor_interp,
    )

    if available_turbines is None:
        available_turbines = np.ones(neutral_positions.shape[1], dtype=bool)

    sim.reset_simulator(
        wind_direction=wind_direction,
        wind_speed=wind_speed,
        available_turbines=available_turbines,
    )
    return sim


def rated_power(sim):
    """Per-turbine rated power [W]."""
    rated_per_turbine = max(
        sim.fmodel.core.farm.turbine_definitions[0]["power_thrust_table"]["power"]
    )
    return rated_per_turbine * 1e3


def farm_rated_power(sim):
    """Farm-level rated power [W]."""
    return rated_power(sim) * sim.n_turbines


if __name__ == "__main__":
    sim = build_fowfsim(
        layout_x=DEFAULT_LAYOUT_X,
        layout_y=DEFAULT_LAYOUT_Y,
    )
    print(f"n_turbines = {sim.n_turbines}")
    print(f"rated power per turbine = {rated_power(sim) / 1e6:.3f} MW")
    print(f"farm rated power = {farm_rated_power(sim) / 1e6:.3f} MW")
