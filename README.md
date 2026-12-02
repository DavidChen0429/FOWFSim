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
MoorPy directly. To regenerate the table:

```bash
python -m fowfsim.mooring_table
```

## Layout

```
fowfsim/
  builder.py        build_fowfsim, rated power, LookupMooring
  simulator.py      FOWFSim, FlorisFOWFSim, MoorPyMooring (MoorPy)
  mooring_table.py  mooring lookup table generator
  inputs/           FLORIS config, sim_cfg.YAML, turbine files
  data/             NREL5MW_Mooring_Table.npz
```
