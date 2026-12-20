# AI Racing · Two ways to teach a car to drive

**[Record Rush V3.9](RecordRush/)** turns the simulator into a standalone racing game. Set a lap, defend it for 60 seconds and edit the course. [Follow development from V3.0 to V3.9](RecordRush/DEVELOPMENT.md).

At PPO update 90 the car completed two laps, then crashed. One update later it completed three laps and stayed on track for the full 20 seconds. That difference shaped the final benchmark. A driver only passes if it reaches two laps **and** survives until the clock runs out.

This project builds two drivers on a common Python simulator. **Neuroevolution** evaluates 500 neural networks, copies the strongest and mutates their descendants. **Proximal Policy Optimization (PPO)** learns a distribution over actions and estimates future rewards from experience. Both control steering and throttle directly.

[How evolution works](EVOLUTION.md) · [How PPO works](PPO.md) · [Historical records and retests](BENCHMARKS.md) · [Every generation and update](HISTORY.md)

## Development sequence

The videos are reconstructions using saved networks and fresh seed-42 runs. Driving footage plays at twice simulation speed. Google Drive may require access to play the videos. Each linked chapter includes the implementation choices, equations and checks behind the footage.

| Stage | Question and result | Mathematics and computer science | Video |
|---|---|---|---|
| 1 · [Simulator](EVOLUTION.md) | Can a car sense walls and follow gates in order? Full throttle straight ahead ends on step 59. | Vectors, ray intersections, fixed timesteps, collision geometry | [Sensor rays](https://drive.google.com/file/d/1ucvG4ZZalAlu4XdgNtUeIFzbz8y7WnKK/view?usp=drivesdk) |
| 2 · [Evolution](EVOLUTION.md) | The first lap appeared in generation 9. Generation 21 produced a clean two-lap driver. | Matrix multiplication, selection, mutation, broadcasting and persistence | [Generation leaders and older drivers](https://drive.google.com/file/d/1Y4vV3fsVNMJK5oJFYxfwLH-1NpElSypn/view?usp=drivesdk) |
| 3 · [Backpropagation](gradient_descent.py) | Training MSE dropped from 1.495 to 0.00509. Error grew outside the training domain. | Derivatives, chain rule, gradient descent and generalization | [Curve fitting](https://drive.google.com/file/d/1ecLvOYpi_3qoGeINhyhvHuw1bp7cLiTs/view?usp=drivesdk) |
| 4 · [Speed diagnosis](PPO.md) | The demo crashed in 15/15 unaided drives. A 450 px/s intervention produced three laps in all 15. | Turning radius, controls, telemetry and experimental design | [Four throttle conditions](https://drive.google.com/file/d/1c6zqbPBKt9ilPS7iGxwLKkQKAX2dZ8OH/view?usp=drivesdk) |
| 5 · [PPO training](PPO.md) | The policy went from zero gates to 36 on the normal start. | Discounted returns, advantage estimation, probabilities and optimization | [Updates 1–100](https://drive.google.com/file/d/16ABlX_qsKNMCCAjyREj0bkxODM4Y8GXv/view?usp=drivesdk) |
| 6 · [Model selection](ppo_evaluation.py) | Sampling every ten updates missed the strongest rolling-start checkpoint. | Seeded sampling, medians, ranking and evaluation frequency | [Three checkpoints](https://drive.google.com/file/d/12jQrg1uoxjA1qhhwhA48OAtdSnV1uYo3/view?usp=drivesdk) |
| 7 · [Validation](BENCHMARKS.md) | The selected standing-start driver completed three laps on 15 original and 20 held-out starts without assistance. | Held-out tests, reproducibility and limits of inference | [Normal, fastest and slowest held-out examples](https://drive.google.com/file/d/1SlkUpY8yB4oNKL-0In0U_1qJU9KAi7NV/view?usp=drivesdk) |

## What the comparison shows

On the same 15 figure-eight starts, the earlier fastest-lap evolution driver and the final standing-start PPO driver both passed 15/15. The former crossed a median of 41 gates and the latter 36. The V2 evolution fitness leader passed 6/15. These are different training histories and selection rules. Only the selected PPO driver was tested on the additional 20 starts. The evidence supports a comparison of these saved drivers. Different budgets prevent a general ranking of the algorithms.

## Reproduce the experiments

Use Python 3.14.2 and CPU PyTorch for the recorded environment. Run from the project root. In Windows PowerShell, substitute `py -3.14` for `python` if needed. The repository contains source and measurements. Training generates weights locally. Use new output paths when repeating runs.

```sh
python -m pip install -r requirements.txt
python racing_env.py
python gradient_descent.py
python reward_experiment.py
python -m unittest -v test_ppo
python benchmark_training.py
```

### Evolution

```sh
python benchmark_evolution.py --seed 42 --generations 58 --out generations.csv --snapshots leaders
python benchmark_evolution.py --model leaders/gen58.npz --out evolved.csv
python main.py evolve
```

The first command starts a separate fresh population and records the generation leaders. The second tests one network across 15 starts. The last opens the ongoing evolutionary trainer and resumes its own saved population if available. Set the active track, display mode and accelerated refresh target (60 FPS by default) in [configs.py](configs.py).

### PPO

```sh
python main.py train --screens 4 --seed 42 --steps 204800 --model models/figure_eight/control42.zip
python main.py train --seed 42 --steps 204800 --rolling-starts --model models/figure_eight/rolling42.zip
python main.py watch --model models/figure_eight/control42.reliable.zip
python benchmark_ppo.py --model models/figure_eight/control42.reliable.zip --unassisted --out original.csv --trace frames.csv
python benchmark_ppo.py --model models/figure_eight/control42.reliable.zip --grid validation --out validation.csv
```

The [accelerated display](training_view.py) shows one live attempt and up to three replays. Use Space to pause or Esc to stop. Omit `--screens` to train headlessly. Omit `--model` on a new visual run to get a unique timestamped directory.

The window targets 60 FPS while training runs at full speed. The live car holds its last real pose during optimization, evaluation and saving. Each replay finishes at 4× before switching to the newest available drive, so intermediate attempts can be skipped. See [training performance](BENCHMARKS.md#training-performance) for frame timing and throughput.

Each completed update saves the latest policy. The best normal-start return goes to `.best.zip`. The best five-start evaluation goes to `.reliable.zip`. To retest the rolling policy, substitute its model path and a new output name.

To reconstruct the demo and resume from its exact training budget, use a separate run. The benchmark without `--unassisted` runs all 60 intervention trials.

```sh
python main.py train --seed 42 --steps 120832 --model models/figure_eight/rebuild.zip
python benchmark_ppo.py --model models/figure_eight/rebuild.zip --out demo.csv
python main.py resume --steps 83968 --model models/figure_eight/rebuild.zip
```

The original demo remains a separate historical checkpoint. Load only trusted model files.

## Generated circuits and the first contact pilot

V2.1 added six circuits and configurable car dimensions, grip and controls. V2.2 introduced multi-track training and compared driver checkpoints on separate validation and test layouts. V2.3 constructs a deterministic spline from a seed and rejects layouts with invalid geometry or a failed reference drive. V2.4 added recoverable wall contact with friction and off-centre impulses.

Run `python main.py circuit drive --seed 923` to drive. Use W/S for power and braking, A/D to steer, R to restart and C to change the camera. Add `--crash-rules` for a clean run. The original rectangular car and solver are preserved in the commit that introduced this section.

The [V2.4 pilot data](evidence/v24.csv) cover five standing starts on each of four layouts. With the original geometry, clean PPO finished 15/20 under crash rules. Fine-tuning the seed-42 policy for up to 204,800 steps on seeds 100–107 selected the 61,440-step model using circuits 200 and 201. It completed 11/20 under recoverable rules. On 923 only one of five attempts finished. Contact counts in this archive measure ticks touching a wall. The [original corner trial](evidence/v24-corner.json) took 36 ticks clean and 35 with a wall redirect across 8,064 candidate lines per mode.

## Rounded car and contact-aware racing lines

The new comparison evaluates two racing-line planners and two PPO policies across 40 matched standing starts. It records every lap, every gate at the common time limit and every distinct wall impact. Read the [implementation, reproduction steps and results](RACING_LINES.md).

## AI Racing Lab

Launch with `python main.py lab` or double-click **Open Racing Lab.cmd** on Windows. Compare the clean and wall-assisted planners on different cars, circuits, and starts, and export results. [Tester guide](RACING_LAB.md)
