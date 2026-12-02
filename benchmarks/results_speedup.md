# FOWFSim solver benchmark

old = git 0706b6b, new = working tree; numpy 2.5.4; python 3.12.16

## Profile: where `take_step` time goes (old code)

| layout | backend | ms/step | set() ms | run() ms | mooring ms | other ms | set()/step | run()/step |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1x2 | moorpy |    207.2 |     72.5 |     21.1 |    112.0 |      1.5 | 11.1 | 9.1 |
| 1x2 | lookup |     92.5 |     69.6 |     20.7 |      0.6 |      1.5 | 11.1 | 9.1 |
| 1x3 | moorpy |    308.3 |     81.5 |     35.0 |    190.1 |      1.7 | 12.1 | 10.1 |
| 1x3 | lookup |    110.1 |     74.8 |     32.9 |      0.7 |      1.6 | 11.7 | 9.7 |

## Equivalence

Reference A = old code + MoorPy (the previous answers). Reference B = new Anderson + MoorPy at tol = 1e-3 (tight solution). 5 winds x 3 yaw vectors per layout; max over all steps.

| layout | variant | max dlayout vs A (m) | max dP vs A (%) | max dlayout vs B (m) | max dP vs B (%) | run()/step | ms/step | non-conv |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1x2 | old relaxation + MoorPy | 0.0000 | 0.0000 | 0.1080 | 0.0201 | 9.1 |    203.0 | 0 |
| 1x2 | old relaxation + lookup | 0.3400 | 0.0905 | 0.3638 | 0.0955 | 9.1 |     93.5 | 0 |
| 1x2 | new relaxation + lookup | 0.3399 | 0.0535 | 0.3638 | 0.0635 | 8.7 |     82.1 | 0 |
| 1x2 | new Anderson + MoorPy | 0.1584 | 0.0184 | 0.0972 | 0.0063 | 2.0 |     30.7 | 0 |
| 1x2 | new Anderson + lookup (default) | 0.3202 | 0.0400 | 0.3143 | 0.0501 | 2.1 |     18.3 | 0 |
| 1x3 | old relaxation + MoorPy | 0.0000 | 0.0000 | 0.7470 | 1.4145 | 10.1 |    299.9 | 0 |
| 1x3 | old relaxation + lookup | 0.7439 | 3.0758 | 0.6850 | 3.0796 | 9.7 |    105.7 | 1 |
| 1x3 | new relaxation + lookup | 0.3766 | 0.0806 | 0.7895 | 1.4096 | 9.3 |     90.9 | 0 |
| 1x3 | new Anderson + MoorPy | 0.1225 | 0.0101 | 0.8695 | 1.4132 | 2.7 |     60.8 | 0 |
| 1x3 | new Anderson + lookup (default) | 0.3671 | 0.1054 | 0.8319 | 1.4067 | 2.8 |     31.3 | 0 |

## Robustness: cold start (neutral layout) vs warm start (`warm_layout`)

| layout | version | start | run()/step mean | run()/step max | non-conv | max dlayout cold vs warm (m) |
|---|---|---|---:|---:|---:|---:|
| 1x2 | old | cold | 12.8 | 13 | 0 | 0.0407 |
| 1x2 | old | warm | 9.1 | 13 | 0 | 0.0407 |
| 1x2 | new | cold | 3.5 | 4 | 0 | 0.1251 |
| 1x2 | new | warm | 2.1 | 3 | 0 | 0.1251 |
| 1x3 | old | cold | 13.1 | 16 | 0 | 0.3334 |
| 1x3 | old | warm | 9.7 | 22 | 1 | 0.3334 |
| 1x3 | new | cold | 3.7 | 5 | 0 | 0.0709 |
| 1x3 | new | warm | 2.8 | 5 | 0 | 0.0709 |

## `fast_relayout` vs `FlorisModel.set()`

40 random layouts / yaws per case, alternating with the same updates through `set()`; max abs difference of FLORIS outputs after `run()`.

| case | turbine velocities (m/s) | thrust coeff. | powers (W) |
|---|---:|---:|---:|
| 1x3, 270 deg | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| 2x2, 250 deg, order changes | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| 1x3, T1 disabled | 0.00e+00 | 0.00e+00 | 0.00e+00 |

## Speedup: old vs new

Per-step time is the median over 3 repeats of 5 winds x 3 yaw vectors (after one warm-up pass), averaged over steps. Build time is one `build_fowfsim` call (includes the greedy reset step).

`new` is the new default (Anderson, `fast_relayout` off); `new+fast` also turns on `fast_relayout=True`. set/run per step counts `FlorisModel.set()` and `run()` calls (the fast path replaces `set()`, so it shows 0).

| layout | backend | old ms/step | new ms/step | speedup | new+fast ms/step | speedup | old set/run per step | new set/run per step | old build ms | new build ms | build speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x2 | moorpy |    204.5 |     29.6 | **6.9x** |     16.9 | **12.1x** | 11.1 / 9.1 | 2.0 / 2.0 |    282.8 |     97.0 | 2.9x |
| 1x2 | lookup |     92.2 |     18.0 | **5.1x** |      5.2 | **17.9x** | 11.1 / 9.1 | 2.1 / 2.1 |    185.8 |     68.8 | 2.7x |
| 1x3 | moorpy |    321.5 |     58.4 | **5.5x** |     35.7 | **9.0x** | 12.1 / 10.1 | 2.7 / 2.7 |    331.5 |    125.6 | 2.6x |
| 1x3 | lookup |    125.3 |     33.9 | **3.7x** |     12.6 | **10.0x** | 11.7 / 9.7 | 2.8 / 2.8 |    243.9 |     93.6 | 2.6x |

Summary:

- moorpy, 1x2: 204.5 ms -> 29.6 ms per step (6.9x); with fast_relayout 16.9 ms (12.1x)
- lookup, 1x2: 92.2 ms -> 18.0 ms per step (5.1x); with fast_relayout 5.2 ms (17.9x)
- moorpy, 1x3: 321.5 ms -> 58.4 ms per step (5.5x); with fast_relayout 35.7 ms (9.0x)
- lookup, 1x3: 125.3 ms -> 33.9 ms per step (3.7x); with fast_relayout 12.6 ms (10.0x)

_total benchmark time: 172.8 s_
