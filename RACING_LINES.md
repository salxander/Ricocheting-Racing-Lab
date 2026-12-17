# Clean and wall-assisted racing

Both planners beat the centerline reference on all 40 starts across circuits 920–927. On every start, the contact planner finished with a faster best lap, a faster two-lap time and more gates than the clean planner. It made at least one distinct dissipative wall impact per start. The PPO pair met the same full ranking on 3 of 40 starts.

| Circuit | Reference two laps (s) | Clean planner (s) | Contact planner (s) | Final gates, reference / clean / contact |
| --- | ---: | ---: | ---: | --- |
| 920 | 17.000 | 15.350 | 14.883 | 40 / 45 / 46 |
| 921 | 17.950 | 16.150 | 15.700 | 40 / 45 / 46 |
| 922 | 15.617 | 14.067 | 13.633 | 40 / 45 / 46 |
| 923 | 16.433 | 14.783 | 14.300 | 40 / 45 / 46 |
| 924 | 18.517 | 16.933 | 16.517 | 40 / 44 / 45 |
| 925 | 17.300 | 15.750 | 15.333 | 40 / 44 / 45 |
| 926 | 15.000 | 13.633 | 13.167 | 40 / 44 / 46 |
| 927 | 18.283 | 16.717 | 16.283 | 40 / 44 / 45 |

The table uses medians to summarize each circuit. The ranking audit checks every start and treats ties as failures. [Planner runs](evidence/planner-runs.csv) · [PPO runs](evidence/ppo-runs.csv) · [Saved planner parameters](evidence/plans)

## Development process

1. **Transfer and validation.** The 204,800-step V2.2 pilot compared fine-tuned PPO, PPO with extra lookahead and neuroevolution. Fine-tuned PPO passed 20/20 at Watkins Glen and 0/20 at Road America. The selected checkpoint from the one-million-step seed-42 experiment passed 20/20 at both. Circuit 923 later exposed a wall solver that could drop almost a full tick of motion after each impact. On a constant-throttle diagnostic with steering 0.1, the old car spent 1,106 consecutive ticks moving below 1 px/s while its forward speed state exceeded 100 px/s. [V2.2 pilot](evidence/v22-pilot.csv) · [Seed-42 retest](evidence/v22-seed-42.csv)
2. **Collision geometry and response.** A capsule is a line segment expanded by a disk. The new test computes the shortest distance between the capsule spine and the finite wall segment, including endpoint contacts. The solver estimates time of impact by bisection, applies inelastic normal and friction impulses, then sweeps the remaining time. Translational and rotational energy are tracked with restitution below one. The display computes ground speed from displacement over the last tick. Three clear ticks separate contact events. The 923 diagnostic now has zero high-speed freeze ticks, 623 contact ticks and 10 distinct events. The old 35-tick assisted sector and 36-tick clean sector are preserved. Both took 36 ticks under the rounded geometry. [Old corner test](evidence/v24-corner.json) · [Rounded corner test](evidence/rounded-corner.json)
3. **Gate tracking.** A forward crossing of the next gate counts along the resolved path even during an impact. The cross product with the gate vector gives the side of the gate. A valid sweep segment must move away from the approach side and intersect the finite gate. The earlier rounded-car comparison dropped crossings during impacts and passed 32/40. [Circuits 920–923 before the fix](evidence/before-gate-fix-920-923.csv) · [Circuits 924–927 before the fix](evidence/before-gate-fix-924-927.csv)
4. **Racing-line search.** The planner smooths the sampled centerline with a periodic Gaussian filter and bounds the apex offset. Curvature estimates the lateral acceleration needed at speed, and backward propagation of the braking bound estimates where to slow down. Pure pursuit converts a lookahead point into steering. An evolutionary search starts with six candidate profiles and mutates candidates from the top three over three generations. Each candidate is simulated from a separate rolling start on the same map. The clean planner rejects contact. The contact planner requires it. Both use map geometry at inference time and search separately for each circuit. The scored starts are all standing starts and are outside the search.
5. **PPO fine-tuning.** Both PPO variants start with the same seed-42 policy and receive 204,800 steps each across seeds 100–107. Validation seeds 200 and 201 select checkpoint 184,320 for clean and 163,840 for contact. PPO estimates advantages and clips changes to the policy. The contact training reward lets time and momentum loss penalize impacts. The saved checkpoints were trained before the gate fix and retested with the current rule. The contact policy finished every run but often tied or lost to clean PPO. It recorded zero impacts on circuits 925 and 927. [Clean PPO validation](evidence/ppo-clean-validation.csv) · [Contact PPO validation](evidence/ppo-contact-validation.csv)

A third planner tests a more aggressive clean line. It sometimes ties or beats the contact planner, including the median two-lap time on 925. The 40/40 result establishes the ranking of the two designated planners. The stronger clean comparison shows the size and limits of the improvement attributable to using contact.

## Reproduce the comparison

Use the project's pinned Python 3.14 dependencies. Run each command from the repository root. FFmpeg is needed for MP4s.

```sh
python main.py circuit drive --seed 923 --planner clean
python main.py circuit drive --seed 923 --planner contact
python race_comparison.py --out results/planners --seeds 920 921 922 923 924 925 926 927
python check_ranking.py results/planners/runs.csv --seeds 920 921 922 923 924 925 926 927
python lap_video.py results/planners
```

To train the two PPO variants with the current gate rule, use a trusted 15-input checkpoint compatible with the figure-eight PPO model.

```sh
python main.py circuit train --source warm.zip --out results/clean-ppo --steps 204800 --crash-rules
python main.py circuit train --source warm.zip --out results/contact-ppo --steps 204800
python race_comparison.py --out results/ppo --seeds 920 921 922 923 924 925 926 927 --ppo results/clean-ppo/selected.zip results/contact-ppo/selected.zip
python lap_video.py results/ppo --ppo results/clean-ppo/selected.zip results/contact-ppo/selected.zip
```

## Best completed laps

All five clips use circuit 926. The renderer replays the recorded start and checks lap ticks, final gates and impacts against the benchmark before encoding.

| Driver | Lap (s) | Impacts during lap |
| --- | ---: | ---: |
| Reference | 7.033 | 0 |
| Clean planner | 6.300 | 0 |
| Contact planner | 6.067 | 2 |
| Clean PPO | 6.267 | 0 |
| Contact PPO | 6.233 | 3 |

## Check whether the selected contact line needs the wall

With recoverable contact disabled and the same saved parameters, the contact planner crashed before completing two laps on all 40 starts. This tests whether the selected lines depend on the wall response. The timing comparison with the stronger clean planner remains a separate check. [Crash-rules retest](evidence/contact-ablation.csv)

```sh
python race_comparison.py --out results/ablation --contact-plans evidence/plans --seeds 920 921 922 923 924 925 926 927
```

## Fresh circuits and repeated contact

The unchanged planners were tested on five starts each on circuits 928–935. Both times and the final gate counts ranked strictly in order across all 40 starts. The contact planner used the wall on 37 of those starts. On three starts on 933, it finished without contact. [Fresh circuit results](evidence/planner-fresh.csv)

An optional screening pass tests the contact candidates with three extra rolling starts. The speeds are 290 or 410 px/s, with heading offsets of up to 3 degrees and lateral offsets of up to 7 pixels. It chooses the fastest candidate from the original search that finishes and makes contact in all three additional simulations. It passed all five standing starts on 933, with four to seven impacts per run. [Circuit 933 retest](evidence/rolling-screen-933.csv)

```sh
python race_comparison.py --out results/fresh --seeds 928 929 930 931 932 933 934 935
python race_comparison.py --out results/rolling-screen --seeds 933 --robust-contact
python check_ranking.py results/rolling-screen/runs.csv --seeds 933
```

The fastest measured planner laps are now on circuit 934. The reference took 6.950 s, the clean planner 6.200 s, and the contact planner 5.983 s with one impact. The best-lap video manifest records the exact starts, simulation ticks and file checksums. [Circuit 926 video manifest](evidence/circuit-926-laps.json) · [Best laps across the recorded comparisons](evidence/best-laps.json)

### Full screening retest

The rolling-start screen passed **80 of 80 standing starts** across circuits 920–935. Each contact run had a dissipative impact and beat the clean planner on best lap, total time through two laps, and gates at the common deadline. The clean planner beat the reference on the same three measures on every start. Circuit 933 was the only circuit whose selected contact parameters changed. [Per-start results](evidence/planner-screened.csv) · [Updated circuit 933 parameters](evidence/plans/933-rolling-screen.json)

```sh
python main.py circuit drive --seed 933 --planner contact --robust-contact
python race_comparison.py --out results/screened --robust-contact --seeds 920 921 922 923 924 925 926 927 928 929 930 931 932 933 934 935
python check_ranking.py results/screened/runs.csv --seeds 920 921 922 923 924 925 926 927 928 929 930 931 932 933 934 935
```

## Best-lap videos

These Google Drive files currently require access from the owner.

| Circuit | Driver | Best lap (s) | Video |
| --- | --- | ---: | --- |
| 934 | Reference | 6.950 | [Watch on Google Drive](https://drive.google.com/file/d/1PiJxZj4YcPlIhR2rgXfTzXzuKtwtaMD_/view?usp=drivesdk) |
| 934 | Clean planner | 6.200 | [Watch on Google Drive](https://drive.google.com/file/d/16b-GALNPleux-8OB5lwxOqtFcBwNZ_6a/view?usp=drivesdk) |
| 934 | Wall-assisted planner | 5.983 | [Watch on Google Drive](https://drive.google.com/file/d/1SMk36D7jGFYnCpp0ddmn3GTi577IBZf5/view?usp=drivesdk) |
| 926 | Clean PPO | 6.267 | [Watch on Google Drive](https://drive.google.com/file/d/1J7mx5zWPHM62i-IZ3amSNPJFzbCzQE4s/view?usp=drivesdk) |
| 926 | Contact PPO | 6.233 | [Watch on Google Drive](https://drive.google.com/file/d/1QZ_0xAOmVD7W-NLPRZaEt_e4ntj52BvE/view?usp=drivesdk) |
