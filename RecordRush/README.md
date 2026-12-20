# Record Rush V3.9

[Development history, V3.0 through V3.9](DEVELOPMENT.md) · [Original plan](GAME_PLAN.md) · [Racing Lab](../README.md)

Double-click **Play Record Rush.cmd** on Windows. For a new computer, install Python 3.12 or newer, open a terminal in this folder and run `python -m pip install -r requirements.txt` followed by `python game.py`. This project contains its own copy of the simulator components it uses. It requires no other racing project, model downloads or GPU.

![Practice on circuit 923](screenshots/race.png)

## Your first race

1. Select Rookie. Follow the white arrows and drive through each green gate. The green car is yours. W or Up accelerates, S or Down brakes, A and D or Left and Right steer. Lift off before a tight turn. A wall scrape is legal.
2. Keep practising until you're happy with your time. A flying lap can be faster than a standing start. Press Space to launch the orange rival. The cars can occupy the same space.
3. Keep lowering your record or press Tab to watch for the remainder of the defence until a comeback is needed. Only a strictly faster lap takes the lead.
4. If the rival beats you, the clock and earnings freeze. Finish your current lap and take one more if needed. Spectators press Space when ready for a warm-up and two timed laps. Win back the lead to restart the clock. The rival must demonstrate a fresh lap.
5. Survive 60 seconds to unlock the next rival. Spend earnings in the garage. Pick one car and one collision preset. The Pinch can be switched back to Classic for free. Both cars always have identical equipment.

**R** resets your car at the start and forfeits the current attempt during a timed comeback. **Esc** pauses or resumes. Leaving a round early forfeits its payout. **M** toggles sound. The game saves your career, records and rival memories locally in `save/`. Closing the game ends an active attempt. Fresh start erases your career after confirmation.

## V3.9 · Physical obstacles

Try **Test settings → Track editor → Obstacles**. Put a barrier across the inside of a bend. Rotate it with **Q / E** or the on-screen buttons in 15° steps before clicking. Put a cone on the other side. Choose **Apply & race** to compare the cost of hitting the cone with taking the long way around. Test races start fresh with all four rivals available, free tools and unlimited points. They never spend career cash or train a career rival.

![Obstacle tools and placement controls](screenshots/objects.png)

In **Career → Track editor**, buy each tool once for both layouts. Each layout has **6 reusable obstacle points** and **8 separate surface points**. Right-click an item to get its points back. Undo reverses placements and removals. Buying a tool is permanent.

| Tool | Unlock | Points | What happens on impact |
| --- | ---: | ---: | --- |
| Cone | $60 | 1 | Light enough to knock away at a small speed cost |
| Tire stack | $120 | 2 | Moves, but a heavy hit can slow or spin the car |
| Concrete barrier | $160 | 3 | Stays put, so angle it to change the approach |
| Traffic island | $140 | 2 | Stays put and forces a choice of passing side |

Keep the striped start clear. Objects must fit on the road without overlapping each other. They can sit on surface edits. A red ring means the spot is invalid. Click for the reason. The editor samples 31 positions across the road and checks for a continuous route with 18 px of clearance on each side of its center. This geometric check cannot guarantee a fast or easy lap with every tuning preset.

Each ghost gets its own identical objects. Cones and tire stacks move on contact and reset when that driver finishes a lap. You see your objects when driving and the rival's while spectating. Contact is legal. Test results count obstacle impacts separately for each driver.

Rookie, Apex and Ricochet plan around obstacles as they come into sight. Vector knows the whole layout from the grid. The route planner weighs clearance and steering changes. The rival tests different passing lines and speeds in background simulations using known starting placements, then can adopt a strategy at a lap boundary. Career rivals remember discoveries on unchanged rematches. Editing a layout clears its discoveries while retaining general driving skills.

Run `python check_obstacles.py` for two-lap navigation checks with stock cars. Across two layouts, four edit sets and four rivals, 32/32 runs finished and three had wall or object contact. These checks use normal sight without background search. In a separate two-lap preview with the first edit set on the standard layout, full prior discovery and search seed 42, Ricochet went from 1251 to 1235 ticks and Vector from 1244 to 1224. Rookie and Apex held at 2144 and 1353 ticks respectively. Each tick is 1/60 second. One seed illustrates possible improvements, not typical gains.

## V3.6–V3.8 · Outsmart the rival

**Try this first.** Race Apex, open **Analysis** on the results screen, and find an orange braking circle. Open **Track editor**, buy Gravel and place it slightly before that circle. Try a different approach in practice. Press Space to release Apex, then press **L** to compare the racing lines. Look for a change in the time gained at the next gate.

![Track editor with racing lines](screenshots/editor.png)

**Edit a course.** Open Track editor from the career menu. Purchases are permanent and shared between layouts. Select a tool, then click on the road or near a wall. The striped start area must stay clear. Road patches cannot overlap other road patches. Wall sections cannot overlap other wall sections. Each layout gets eight reusable placement points.

| Tool | Price | Points per use | Effect |
|---|---:|---:|---|
| Boost | $100 | 2 | Accelerate up to the car's speed limit. |
| Ice | $75 | 2 | Reduce cornering grip to 35%. |
| Gravel | $60 | 1 | Lose speed, especially on a fast approach. |
| Spring wall | $120 | 2 | Bounce off with less drag. |
| Sticky wall | $90 | 2 | Lose speed and rebound very little. |

Right-click a patch or select **Erase** to return its points. Undo and Clear affect the draft. **Discard edits** leaves purchases intact. **Apply** saves to the active layout. **Apply & practice** starts with your selected rival. Switch layouts in the Garage. Each course arrangement has separate player records. Both cars use identical surface and wall physics. Career edits are separate from test tracks.

**Read the race.** Green is you, orange is the rival. Circles mark braking starts, crosses show impacts. Press **L** during defence to toggle live trails and best lines. **Analysis** compares the best valid laps, average speeds, contacts and the sections where each side gained the most. The start to gate 1 is the first section. The editor retains the last completed round for each layout. Select **Last race analysis** to see that round's original patches while keeping your draft.

![Lap analysis](screenshots/analysis.png)

**Know the competition.** Regular rivals see modifications within a forward half-circle. They estimate their own movement between observations and discover unexpected changes with a delay. They can react immediately upon receiving a delayed observation. They only commit a learned strategy at a lap boundary. They remember discoveries for unchanged rematches. Editing a layout clears those discoveries for everyone on that layout and keeps learned driving strategies. No search runs during practice.

| Career rival | Reaction delay | Decisions/s | Sight | Style |
|---|---:|---:|---|---|
| Rookie | 250 ms | 10 | 240 px | Brakes early |
| Apex | 150 ms | 20 | 320 px | Clean lines |
| Ricochet | 100 ms | 30 | 390 px | Wall rebounds |
| Vector | None | 60 | Full layout | Full precision and eight search candidates |

Defeat Ricochet to unlock Vector. It sees all edits upfront, still uses the same car and must post real laps. Control precision does not guarantee an optimal line.

## Career garage

Choose **Cars** or **Collisions**. Buy & equip pays once and immediately selects the item. Swap between owned items or return to Stock for free. Higher prices buy more extreme handling, which can be harder to master. The Track tab switches layouts.

Braking is part of the car. Wall friction is part of the collision preset. Existing Race brakes purchases become Late Braker and Low-drag walls purchases become Polished Rails. Both preserve the previous settings and records. Switching presets replaces those effects. Each car, collision and layout combination has its own lap record.

![Cars](screenshots/garage0.png)

![Collisions](screenshots/garage1.png)

### Reverse gear

**Garage → Reverse** costs $150 once. Switch it on or off for free with any car. Both drivers receive the same gear. A rival that makes almost no progress for 0.75 seconds can back out and steer toward the racing line. A backwards gate crossing earns no progress.

Hold **S** or **Down** to brake. Keep holding for 0.25 seconds at rest to engage reverse. The speed display shows **REV** while backing up. Hold **W** or **Up** to slow down and drive forward again. The career reverse limit is 150 px/s.

Use **Test settings → Free garage → Reverse** for the same gear at no cost. **Car handling → Reverse speed** also lets you choose 25–250 px/s, or zero to disable it. Test presets and results include this setting. Reverse defaults to off for older setups.

## Camera and solo testing

Press **C** or click the camera button during any drive to switch between the full track and a closer view. The follow camera looks ahead as speed increases. While watching, it tracks the rival.

Select **Test settings** at the bottom of the career menu. Adjust **Car handling**, **Steering** and **Body & collisions** with the sliders or plus and minus buttons. White ticks mark the original settings. **Reset all tabs** restores stock values. **Enter** starts a solo test on the selected test layout and saves the selected values in `save/test-settings.json`.

Press **T** during a test to edit the setup. The next test starts a new lap comparison and shows the previous test's best time for this session. Test laps are separate from career records. The free test garage is available before a solo drive. Career purchases and rewards stay separate. To compare setups, try changing one value at a time and run several flying laps.

![Solo camera](screenshots/follow.png)

### Low-speed steering

In **Test settings → Steering**, try an 80% low-speed cut with a 120°/s turn rate limit, 0.20 s response time and 450 px/s full steering speed. Increase the cut to 95% for a gentler start.

- **Low-speed cut** reduces the steering turn rate through 100 px/s or half the full steering speed, whichever is lower. The reduction then fades smoothly.
- **Turn rate limit** caps steering rotation after the cut. The cap fades over the final quarter of the selected speed range. Wall impacts can still spin the car.
- **Response time** sets how long a held key takes to reach full input at any speed. Releasing stops steering immediately. Changing direction restarts the ramp.
- **Full steering speed** ends both the cut and the cap at this speed or the car's top speed, whichever comes first.

Both drivers use the same settings. Old setups retain their 300 px/s threshold, with response time and turn rate limit off.

![Steering settings](screenshots/steering.png)

## Free test garage and track editor

1. From **Test settings**, open **Free garage**. Mix any car with any collision preset. Each selection replaces just that group of sliders. You can still adjust individual values or load a named preset.
2. **Switch layout** alternates Classic and The Pinch. Each has an independent test draft saved in `save/test-tracks.json` when applied.
3. Open **Track editor**. Place any number of patches and obstacles for free. The start area and overlap rules still apply. Right-click to erase. Choose **Apply** to return to settings or **Apply & race** to pick a rival.
4. On **Race AI**, switch **Reactions** between Career and Instant. Career uses each rival's reaction delay and control precision. Instant removes the delay and gives full precision. Rookie, Apex and Ricochet still have limited sight. Vector always sees the entire course with instant control. Learning starts fresh each race.
5. **Compare results → Load** restores car settings, layout, placements and reaction selection for a rematch. Older results default to unedited Classic and Instant. Named car presets are independent of your track.

![Test rival selection](screenshots/free-choose.png)

## Presets and AI test races

In **Test settings**, choose **Save as…**, type a name (up to 14 characters), then press Enter. The preset captures all three tabs. Reusing a name asks for confirmation before replacing it. **Presets** lets you load or delete saved setups. An asterisk indicates edits to a loaded preset.

Choose **Race AI** with a saved or unsaved setup. Select any rival and press Space. Both cars start from rest on the selected layout with identical settings. The fastest valid lap in 60 seconds wins. Compare the live gap and completed laps, press C to switch camera or Esc to pause and restart. T returns to settings and abandons the run. Only completed tests are logged.

**Compare results** lists recent races first. Load any row to recover the exact settings, even after replacing or deleting a preset. Presets and race history live in `save/test-library.json`. Each test rival starts fresh and uses a repeatable sequence of search seeds. Results can vary if the computer misses a search deadline. Extreme settings can prevent a driver from completing a lap. A missing lap is shown as a dash.

![AI test race](screenshots/trial-2.png)

## Rival learning

A background CPU process tests racing lines by simulating two laps from a common rolling start. Rookie explores two new candidates per lap, Apex four and Ricochet six, plus comparison runs. Rookie and Apex reject wall contact in previews. Ricochet can select faster rebounds. All actual wall contacts are legal. A ready improvement can be applied only at a lap boundary. Late results wait for another crossing. Each opponent remembers its plan by setup and can seed an unfamiliar setup with its last plan. Preview times never score.

## Verification

Run `python -m unittest -v test_game test_trials test_garage test_surfaces test_free_editor test_reverse test_obstacles` for the rules, controls, physics, presets and save tests. Run `python benchmark.py` for a 60-second offscreen spectator test. It uses an artificial one-tick record to keep the timer running and does not touch your save.

Run `python check_garage.py` to check the four career rivals on both layouts across 81 car and collision combinations. If a two-lap run never touches a wall, the check reuses that result for all wall settings. A V3.8 offscreen Ricochet run with four track edits and live lines measured 60.2 FPS, a 17.4 ms 95th percentile frame interval, eight laps and four plan changes with no late searches. The best lap took 410 ticks (6.83 s). Search is randomized. These figures exclude physical display latency and human reactions.

For the first human playtest, check whether a new player can understand the gates, recover from losing the lead and afford a meaningful purchase. Compare repeat wins across all four career rivals and both layouts. Prices, rival speeds and reward rates are initial tuning values.

See the [development roadmap](GAME_PLAN.md) for the original scope and playtest goals.
