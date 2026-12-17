# AI Racing Lab

On Windows, double-click **Open Racing Lab.cmd**. You can also run `python main.py lab` from the project folder. The lab uses the project's Python dependencies and the standard Tk desktop interface. On a fresh checkout, install the dependencies first with `python -m pip install -r requirements.txt`.

## Start with a benchmark

1. Keep generated circuit **923**, the **standard car**, and the five standing starts selected. Choose **Run benchmark**.
2. Open the **Cars** tab and try **Load agile preset**. Keep **Include standard car** checked to compare both cars on the same starts.
3. Choose **Compare standard and tuned** to see whether the AI benefits from planning for the selected car. Start with three tuning rounds.
4. Open the results folder to share the CSV files and the experiment settings. Every experiment gets its own folder.

## What each choice does

- **Circuits.** Choose named tracks, enter comma-separated procedural seeds, or use both. A seed gives the same generated circuit on another computer with the same version of the simulator.
- **Cars.** The standard car matches the original setup. The agile preset raises grip and the maximum steering angle. Custom settings change the actual simulator car for every driver in that group. The reference recalculates its plan using that same car.
- **Starts.** Presets shift the car sideways, rotate it at the start line, or give it a rolling start. A custom start can combine all three. The lab records starts that overlap a wall or exceed the car's top speed as skipped.
- **Test standard plans.** The lab builds each planner's standard-car plan once per circuit and reuses it for each selected car. This measures how that controller transfers to changed physics.
- **Tune for selected cars.** Each AI searches for a racing line and speed profile using the selected car. It tests candidate plans on separate rolling starts, then evaluates the chosen plan on the starts you selected. The wall-assisted planner requires contact in its tuning checks. This is evolutionary racing-line tuning. It does not retrain the project's older PPO networks.
- **Compare standard and tuned.** Runs both planner variants and a shared reference for each circuit, car and starting position.
- **Time limit.** All drivers in a group get the same number of simulation ticks. A longer limit helps slower cars complete laps. A full-speed benchmark runs without drawing each simulation frame.

## Read the results

The table groups each driver by circuit and car. **Lap / starts** counts how many runs completed at least one lap and survived to the deadline. **Median lap** is the median of those runs' fastest laps. Lower is better. **Gates** is the median final count across attempted runs, including crashes. Higher is better when comparing the same circuit, starts and time limit. Use the crash and skip counts alongside the times. A clean run should have zero impacts. A wall-assisted run can finish without an impact, which the raw CSV records.

- `summary.csv` contains the grouped results, including the fastest lap in each group.
- `runs.csv` records every attempt, including initial conditions, completed laps, final gates, impacts, and skip reasons.
- `experiment.json` records the circuit choices, full car settings, tuning method, candidate budget, and selected controller parameters.

Press **Stop** to stop after the current attempt or plan search. Completed attempts are still saved. Existing AI checkpoints and historical benchmark files are untouched.

## Change wall physics

Use **Collisions** to set how much the car rebounds, how quickly a scrape slows it, and how quickly sliding and spin settle. The default values reproduce the existing wall response. Changes apply to wall-assisted runs and their ghost races. The reference and clean planner still stop on wall contact. **Test standard plans** keeps the original planner assumptions so you can measure transfer. **Tune for selected cars** uses the new wall settings in its candidate simulations.

For a clean comparison between two collision setups, use the same circuits, cars, starts, and time limit, and give each benchmark a different name.

## Sort, replay, and race

Click a result column to sort. Click it again to reverse the order. Each row has a test ID and identifies the circuit, car, driver, and planning method. Use **Open saved benchmark** to return to a previously exported results folder.

Select a row and click **Watch best run** or **Race ghost**. The lab saves the complete attempt that had the fastest lap among runs that survived the deadline. If none completed a lap and survived, it keeps the attempt that reached the most gates. Skipped rows with no recorded attempt have no replay.

- **Replay.** Space pauses, **B** jumps to the fastest lap, left and right seek one second, and **R** restarts.
- **Ghost race.** Press **Space** to start and **WASD** or arrow keys to drive. You get the same car, grid position, heading, launch speed, wall rules, and time limit as the selected recording. The ghost follows the recording and cannot hit your car. Compare your gates and best lap against the recorded run.
- **Escape** closes either view. A saved benchmark from before replay support can still be opened and sorted.
