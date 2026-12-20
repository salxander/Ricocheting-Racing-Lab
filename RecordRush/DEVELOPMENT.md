# Record Rush development history

[Play V3.9](README.md) · [Original prototype plan](GAME_PLAN.md) · [Racing Lab experiments](../README.md)

Record Rush grew from a question about racing AI. Could a human beat an improving driver by choosing **where the race gets difficult**? The player can practice indefinitely, then has to defend a time while the rival experiments. Both get the same hardware and course.

**Source availability.** This folder contains the complete V3.9 game. V3.0–V3.5 follow the prototype roadmap and V3.6–V3.8 describe the subsequent features by milestone. Earlier standalone builds were unavailable for this archive. Links below point to the implementation in V3.9. The original plan preserves proposals that changed during playtesting.

## V3.0 · Make the record the opponent

1. Bring Circuit 923, ordered gates, the rounded car body and recoverable wall contact into a standalone game. Keep the lab's training dependencies out of the game.
2. Let the player set a valid record before releasing the rival from rest. Both cars can take the same line without pushing each other. The player can keep improving while the rival drives.
3. Count elapsed simulation ticks. At 60 Hz a defence lasts 3,600 ticks. Compare integer times before rounding for display. A tie leaves the record intact. A forward gate crossing on the resolved collision path counts.

**Check** — Skip a gate, then try a legal wall scrape. Only the ordered lap should count. Follow the physics update in [car.py](car.py), [wall_contact.py](wall_contact.py) and the round in [challenge.py](challenge.py).

## V3.1 · Improve a rival during play

The lab explored neural evolution and PPO. Running a new neural training job during a short race would make the experience depend on the player's hardware. The game instead varies a small set of driving parameters and evaluates candidate lines in a background CPU process.

1. Seed the controller with a remembered strategy or a rival-specific baseline.
2. Perturb six parameters with bounded random changes. Simulate two laps from a common rolling start. Rank successful previews by elapsed ticks, then contacts. Rookie and Apex seek contact-free previews. Ricochet can exploit a rebound.
3. Adopt a ready plan at a lap boundary. If the worker is late, keep driving. Only a lap completed in the visible race can take the lead.

**Check** — Watch successive laps and compare the live record with the preview process in [rivals.py](rivals.py), [preview.py](preview.py) and [line_driver.py](line_driver.py). The worker never writes a lap directly onto the scoreboard.

## V3.2 · Give the player a comeback

Spectating created a fairness issue. A player who had put the controls down needed time to get up to speed. The round became a state machine with practice, defence, Last Chance and results.

- Freeze the rival's target, countdown and earnings on a takeover.
- A driver finishes the current lap and gets one more attempt. A spectator gets a warm-up followed by two timed laps.
- A successful comeback resumes the remaining time. The rival must demonstrate another faster lap.

**Check** — Try losing the lead while driving and while watching. Compare the attempts and frozen clock in [test_game.py](test_game.py) and [challenge.py](challenge.py).

## V3.3 · Make upgrades a strategic choice

Pay for time defended. For rival rate *r* and elapsed ticks *t*, the payout is floor(*t* × *r* / 60), plus 30 × *r* for surviving the full minute. Unlocked rivals pay progressively more.

The first shop offered brakes, wall friction and a harder layout. Later revisions folded braking into car presets and friction into collision presets to avoid stacking hidden modifiers. Eight purchasable cars and eight collision presets supplement Stock. Both drivers use identical settings. A record belongs to its own combination of equipment and layout.

**Check** — Compare Classic and The Pinch with the same car, then change just the wall preset. See [garage.py](garage.py), [layouts.py](layouts.py), [test_garage.py](test_garage.py) and [check_garage.py](check_garage.py).

## V3.4 · Preserve a career

Defeating each rival unlocks the next. Store wins, purchases, best laps and learned strategies locally. Write a temporary file, replace the career file and retain a backup to recover from interrupted saves. Completing a round pays once. A confirmed fresh start clears the career.

**Check** — Reload after buying equipment and after a loss. Verify that the money, equipment and opponent memory survive. See [Career in challenge.py](challenge.py) and [test_game.py](test_game.py). Local saves stay outside Git.

## V3.5 · Make handling testable

The prototype gained menus, sound, pause, a launcher and a choice between a full circuit view and a closer camera. The testing tools then grew alongside career development.

1. Isolate practice physics and named presets from career progress. Race a temporary opponent on equal equipment and keep comparable results.
2. Address oversteer with a short wheelbase and large steering angle. Add a low-speed reduction up to 95%, a turn-rate cap, steering response time and a speed for reaching full steering. These separate how quickly the input changes from how quickly the vehicle rotates.
3. Save the test settings with the result so the player can repeat a comparison.

**Check** — Change one setting between runs and compare lap times. See [camera.py](camera.py), [physics.py](physics.py), [tuning.py](tuning.py), [test_menu.py](test_menu.py) and [test_trials.py](test_trials.py).

## V3.6 · Give human strategy room to work

Harder handling often helped the computer because it could correct mistakes instantly. Model delayed observation, discrete steering and different decision rates. Use a short history of inputs to predict movement since the last observation.

| Rival | Delay | Decisions per second | Sight distance | New candidates per search |
| --- | ---: | ---: | ---: | ---: |
| Rookie | 250 ms | 10 | 240 px | 2 |
| Apex | 150 ms | 20 | 320 px | 4 |
| Ricochet | 100 ms | 30 | 390 px | 6 |
| Vector | 0 ms | 60 | Whole layout | 8 |

Defeating Ricochet unlocks Vector. Full information and precision still leave the problem of finding a fast line. See [perception.py](perception.py) and [rivals.py](rivals.py).

## V3.7 · Let players design a challenge

Add boost, ice and gravel to the road and spring or sticky sections to the walls. Convert mouse coordinates into track coordinates, snap wall tools to nearby segments and protect the start. A permanent purchase unlocks a tool. Each layout has eight reusable surface points.

Keep each rival's known edits separate from the actual physics. A regular rival discovers a change inside its forward view. Reuse discoveries on rematches, invalidate them after an edit and retain general driving parameters. Vector sees the layout immediately.

**Check** — Place gravel before a braking zone. Rematch, then move it. Compare discovery counts in [editor.py](editor.py), [surfaces.py](surfaces.py) and [test_surfaces.py](test_surfaces.py).

## V3.8 · Explain time gains and test freely

Record samples along the lap, mark braking and contact, and compare times at successive gates. Overlay the best lines after a race or in the editor. A sector difference helps distinguish a slow corner from time already lost on entry.

The free editor brought unlimited placements and all four rivals into Test settings. Choose career reactions or instant controls. A later recovery update added switchable reverse for $150 in career and free adjustment in tests. Hold brake at rest to reverse. Rivals can back out when stuck.

**Check** — Compare the same layout under both control modes. Review [telemetry.py](telemetry.py), [analysis_view.py](analysis_view.py), [test_free_editor.py](test_free_editor.py) and [test_reverse.py](test_reverse.py).

## V3.9 · Make obstacles physical

1. Add movable cones and tire stacks, fixed islands and barriers rotatable in 15° steps. Give obstacles six career points independent of the eight surface points.
2. Represent the long barrier as a segment with rounded ends. Round objects use coincident endpoints. Test the moving car against these shapes over small travel intervals. Transfer impulse to movable objects and damp their velocity. Each ghost has its own copy, reset every lap.
3. Sample 31 lateral offsets across the road. Reject blocked positions, then use dynamic programming to connect positions around the circuit. The cost combines distance from a preferred line, clearance and the size of lateral changes. Reject an edit if the planner cannot connect a loop with the required clearance.
4. Plan around discovered objects. Compare passing sides and approach speeds in the background. The simulated course starts with the same placements as a live lap.

**Check** — Try a staggered barrier pair, then attempt to close the remaining gap. The geometric check cannot guarantee that every custom car can negotiate every accepted route. See [obstacles.py](obstacles.py), [routing.py](routing.py), [test_obstacles.py](test_obstacles.py) and [navigation scenarios](check_obstacles.py).

## Measurements and reproduction

Run these commands from this folder after [installation](README.md). The historical milestones have design checks above. Recorded timings are available for the later builds only.

| Build | Offscreen defence | Average FPS | 95th percentile frame interval | Late plans |
| --- | --- | ---: | ---: | ---: |
| V3.8 | Ricochet, four surface edits, live lines | 60.2 | 17.4 ms | 0 |
| V3.9 | Ricochet, four surface edits, three obstacles, live lines | 60.5 | 17.1 ms | 0 |

These are individual 60-second runs with different layouts of edits. The numbers describe responsiveness under each workload. They do not establish a speed improvement.

- `python -m unittest -q` exercises the game rules, saves, editor, collisions and strategy search. V3.9 passed 44 tests.
- `python check_obstacles.py` covers two layouts × four sets of edits × four rivals with stock equipment and ordinary sight. All 32 runs completed two laps. Three touched a wall or object. Background search was disabled for this check.
- `python benchmark.py` runs the current offscreen defence with the background worker active.
- `python check_garage.py` checks car and collision combinations across the two layouts.

### Did route search help?

On Classic with the first obstacle scenario, stock equipment, known placements and seed 42, compare two rolling-start laps before and after one search. Times are simulation ticks at 60 Hz.

| Rival | Starting strategy | Selected strategy | Seconds saved |
| --- | ---: | ---: | ---: |
| Rookie | 2,144 | 2,144 | 0 |
| Apex | 1,353 | 1,353 | 0 |
| Ricochet | 1,251 | 1,235 | 0.27 |
| Vector | 1,244 | 1,224 | 0.33 |

The two faster rivals improved in this example. A single seed and layout cannot predict performance on other courses. Run `python compare_routes.py` to repeat this comparison.

