# Benchmark notebook

[Experiment index and videos](README.md) · [Evolution](EVOLUTION.md) · [PPO](PPO.md) · [Every generation and update](HISTORY.md)

## Measurement rules

A **clean finish** requires two or more laps and survival through step 1,200 (20 seconds). A faster driver that later crashes fails. For evolution, a car retired for refusing to move also fails. A gate is counted only in order. The figure eight has ten gates, the oval eight.

- **Original grid.** Cross 0°, −5°, +5°, −3°, +3° with offsets of 0, −10 and +10 pixels. All 15 begin from rest.
- **Development subset.** Five starts from the original grid inform PPO selection. The original grid is therefore partly in sample.
- **Held-out grid.** Cross −4°, −2°, +2°, +4° with offsets of −15, −5, 0, +5 and +15 pixels. The standing policy was selected before these 20 trials.
- **Evidence.** Archived records are values from the older and V2 record files. Retests run archived networks on current code. Fresh runs use seed 42. Missing historical data stays unreported. Fitness, reward and elapsed seconds have different units.

## Training performance

Run `python benchmark_training.py` to time the four-panel display, sensor readings and the first evolution generation. The [benchmark](benchmark_training.py) uses a temporary folder for checkpoint files. It sets SDL to draw offscreen, so physical monitor timing and the desktop compositor are outside the measurement.

Each entry is the median of three trials on the same Windows machine with an Intel Core i7-14700HX, CPU Torch with one compute thread and seed 42. The same script ran against the [previous source](https://github.com/salxander/fuzzy-fortnight/commit/401396c28135cb13d1915dac132e527c62e1233e) and the optimized source. Each trial warmed up for 64 steps before starting a fresh four-update run. Frame gaps measure elapsed time between draw calls. The evolution test covered the same 23,927 driver decisions in every trial.

| Measurement | Before | Optimized |
|---|---:|---:|
| Four-panel PPO redraws per second | 17.40 | 60.00 |
| Median time between redraws | 33.65 ms | 16.63 ms |
| 95th percentile time between redraws | 34.66 ms | 17.14 ms |
| Longest gap per run | 1,094.87 ms | 21.70 ms |
| Gaps over 100 ms per run | 4 | 0 |
| Four PPO updates, 8,192 steps | 9.738 s | 9.640 s |
| 10,000 PPO observations at the starting pose | 1.270 s | 0.388 s |
| Evolution generation 1, driver evaluations per second | 58,889 | 76,344 |

The main improvement was consistent redraw timing. The ranges of total PPO training times overlapped. The optimized version also reduced the cost of deterministic evaluation. A separate five-start test of the saved update-100 driver took 2.57 seconds before and 0.89 seconds after. Both passed 5/5 with a median of 36 gates and 11.717 seconds through lap two.

A full four-panel run with 204,800 steps averaged 60.00 redraws per second across 14,904 intervals, with a maximum gap of 31.64 ms. The accelerated evolution display averaged 57.91 FPS through five generations. Its longest gap was 56.13 ms. Generation transitions still require creating new networks and saving a checkpoint.

**Regression checks.** All 16 tests passed. The new runs reproduced all 100 standing-start PPO update records, all selected policy parameters, 60 demo trials, 35 unassisted trials and all 58 evolution generation records.

## Evolution records and current retests

The two record columns come from different saved drivers. Generation numbers belong to their own runs. V2 has no populated oval record.

| Archive | Peak fitness | Generation | Fastest lap | Generation |
|---|---:|---:|---:|---:|
| Earlier figure eight | 42,537.83 | 279 | 4.467 s | 206 |
| Earlier oval | 44,034.64 | 56 | 3.433 s | 27 |
| V2 figure eight | 34,607.09 | 58 | 5.400 s | 57 |

[Retest code](benchmark_evolution.py) uses the same batched vehicle update as training. “Normal” counts completed laps before stopping. Median gates includes failures.

| Saved network | Normal laps | Normal steps | Clean / 15 | Median gates |
|---|---:|---:|---:|---:|
| Earlier figure eight, peak fitness | 4 | 1,200 | 14 | 42 |
| Earlier figure eight, fastest lap | 4 | 1,200 | 15 | 41 |
| Earlier oval, peak fitness | 5 | 1,200 | 2 | 23 |
| Earlier oval, fastest lap | 2 | 567 | 0 | 7 |
| V2 figure eight, peak fitness | 3 | 1,200 | 6 | 14 |
| V2 figure eight, fastest lap | 3 | 1,200 | 2 | 14 |

The V2 fastest-lap driver crashed on the very last normal step. Its step count alone would incorrectly imply success. The earlier figure-eight leader had far more generations of training. These records cannot isolate a version effect.

**Fresh V2 experiment.** Generation 1 had zero completed laps among 500 cars. Generation 9 had one. Generation 21 had one clean finish. Generation 58 had 61 cars completing at least one lap and 17 clean finishes. The fresh run reproduced the historical peak fitness of 34,607.08891653052 and the 5.40 s record first seen at generation 57. No complete original generation log was available.

## PPO speed diagnostic at 120,832 steps

The archived 60-drive CSV and the local repeat agreed on all original columns. Thresholds are in px/s. An override is one step where positive throttle was replaced with zero. The car can briefly exceed the threshold.

| Threshold | Survived / 15 | Laps per run | Median gates | Overrides | Median seconds to lap two |
|---|---:|---:|---:|---:|---:|
| None | 0 | 1 | 13 | 0 | — |
| 350 | 15 | 2 | 26 | 2,630 | 15.217 |
| 400 | 15 | 2 | 28 | 2,235 | 14.417 |
| 450 | 15 | 3 | 31 | 2,244 | 13.850 |

On the normal start the unaided policy reached gate 13 and crashed at step 575. At +5° it crossed only ten gates and crashed at 489. The 450 intervention yielded 31 gates on both starts. This is an evaluation intervention only.

## PPO checkpoint comparison after a 204,800-step budget

Every run below is unassisted. Time is cumulative from the start through lap two among clean finishes. An em dash means no qualifying run. Both training runs used the same architecture, seed and reward. The only planned change was the reset speed distribution.

| Reset mode | Selection | Update | Clean | Crashes | Median gates | Median seconds |
|---|---|---:|---:|---:|---:|---:|
| Standing | Five starts | 100 | 15/15 | 0 | 36 | 11.717 |
| Rolling mix | Five starts | 90 | 0/15 | 15 | 9 | — |
| Standing | Highest return | 91 | 15/15 | 0 | 36 | 11.533 |
| Rolling mix | Highest return | 92 | 10/15 | 5 | 34 | 11.958 |
| Standing | Five starts, held-out evaluation | 100 | 20/20 | 0 | 36 | 11.725 |

The highest-return standing policy reached lap two slightly faster on the original grid. Only the preselected update-100 checkpoint went through the held-out check. On all 35 starts it completed three laps, crossed 36 ordered gates and survived with no throttle overrides. A second pass on the 20 held-out starts reproduced the summary CSV exactly.

**What changed.** The original control reached the demo's normal-start return of 349.58842 at update 59. It improved with additional standing-start training. The fresh 100-update control CSV matches the archived log byte for byte. Rolling starts did not improve this seed. The results do not establish that rolling starts always hurt or that either algorithm is universally faster.

**Reproduction checks.** Python 3.14.2 on Windows, CPU Torch 2.15.0, Stable-Baselines3 2.9.2, Gymnasium 1.4.0 and NumPy 2.5.0. The original control history SHA-256 is `babac7d3ff08b18f86d774e81cf848ea73c3eced62f447ffde624f5f5c09015f`. The prior test suite grew from three PPO checks to eleven including rendering and checkpoint validation. All eleven passed in the clean source directory.
