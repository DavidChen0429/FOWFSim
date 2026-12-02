"""Basic FOWFSim run: build a floating farm, compare greedy vs. yawed, plot the wakes.

    pip install -e .        # once
    python example.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import fowfsim  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def report(sim, label):
    """Print per-turbine power and platform offsets for the current state."""
    powers = sim.get_powers()                                 # [W]
    offsets = sim.repositioned_layout - sim.neutral_positions  # (2, N) [m]
    print(f"\n--- {label} ---")
    print(" turbine   yaw [deg]   power [MW]   surge [m]   sway [m]")
    for i in range(sim.n_turbines):
        print(f"   T{i}     {sim.applied_yaws[i]:8.1f}   {powers[i] / 1e6:10.3f}"
              f"   {offsets[0, i]:9.2f}   {offsets[1, i]:8.2f}")
    total = powers.sum()
    print(f" farm power: {total / 1e6:.3f} MW "
          f"({100 * total / fowfsim.farm_rated_power(sim):.1f}% of rated)")
    return total


# 1. Build the simulator from neutral turbine positions (3-turbine row, 5D spacing).
#    The default moor_model="lookup" uses the packaged NREL 5MW mooring table;
#    pass moor_model="moorpy" to solve the mooring equilibrium with MoorPy instead.
#    Building also runs the greedy (zero-yaw) steady state.
sim = fowfsim.build_fowfsim(
    layout_x=[0.0, 630.0, 1260.0],
    layout_y=[0.0, 0.0, 0.0],
    wind_speed=8.0,
    wind_direction=270.0,
)
greedy_power = report(sim, "Greedy (zero yaw)")

# 2. Apply yaw misalignments [deg]. Each step re-solves the coupled
#    FLORIS wake / mooring repositioning until the platforms settle.
sim.take_step(np.array([20.0, 10.0, 0.0]))
yawed_power = report(sim, "Yawed")
print(f"\nPower gain over greedy: {100 * (yawed_power / greedy_power - 1):+.2f}%")

# 3. Plot the hub-height flow field at the repositioned layout.
sim.get_wake_snapshot(
    title="FOWFSim: yawed, repositioned layout",
    yaw_angles=np.atleast_2d(sim.net_yaws),
)
plt.savefig(OUT / "example_wake.png", dpi=130)
print(f"Wake snapshot saved to {OUT / 'example_wake.png'}")
