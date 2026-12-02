"""FOWFSim: low-fidelity steady-state floating offshore wind farm model.

Couples FLORIS (wakes) with MoorPy (quasi-static mooring), or with a
precomputed NREL 5MW mooring lookup table for speed.
"""
from .builder import (
    FLORIS_FILE,
    MOORING_TABLE,
    SIM_CONFIG,
    LookupMooring,
    build_fowfsim,
    farm_rated_power,
    rated_power,
)
from .simulator import FOWFSim, FlorisFOWFSim, MoorPyMooring

__all__ = [
    "build_fowfsim",
    "rated_power",
    "farm_rated_power",
    "FOWFSim",
    "FlorisFOWFSim",
    "MoorPyMooring",
    "LookupMooring",
    "FLORIS_FILE",
    "SIM_CONFIG",
    "MOORING_TABLE",
]
__version__ = "0.1.0"
