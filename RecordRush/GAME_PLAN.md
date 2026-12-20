# From Racing Lab to a playable game

Players have unlimited practice to set a lap time, then release a learning rival and defend their record for 60 seconds. Earnings let them shape the next challenge so their record becomes harder to beat.

## In scope

- **Complete playable prototype.** Give testers a full three-rival career with menus, a racing display, sound effects, the shop and saved progress. Prioritize readable race information and responsive controls.
- **Practice.** Take as many laps as needed with the current car and track. The player chooses when to release the AI.
- **Defend.** The rival starts from rest at the line. The 60-second countdown and earnings begin immediately, including the time the rival spends accelerating. Players can keep driving to lower their time or watch the rival try to beat it.
- **Last Chance while driving.** When the AI beats the record, the player can finish the current lap and gets one extra full lap to reclaim it. Losing both chances ends the round.
- **Last Chance while watching.** Wait until the player is ready. Give them one untimed warm-up lap to build speed, then two timed laps to beat the frozen target. The first successful timed lap resumes the defence immediately. Losing both timed laps ends the round.
- **Frozen target.** The AI can keep searching during Last Chance. The time to beat stays fixed until the player reclaims the lead or loses the round.
- **Clock and earnings.** Both pause during Last Chance. A successful comeback resumes the countdown and earnings from where they stopped. If the player loses, they keep the money earned before Last Chance and miss the survival bonus.
- **After a comeback.** The rival must drive a complete, visible lap alongside the player before it can reclaim the record. Only the time it actually posts counts.
- **Learning.** The AI tests racing lines in the background and can change its strategy once per lap, when it crosses the finish line. It carries its speed and position into the next lap.
- **First career.** Start with Rookie, who learns conservative braking. Unlock Apex, who searches for fast clean lines, then Ricochet, who experiments with wall rebounds. Each rival remembers its own strategy.
- **Wall contact.** Laps with scrapes or rebounds count for both drivers against every rival. Rookie and Apex try to avoid walls. Ricochet actively looks for faster lines that use them.
- **Sharing a line.** The cars pass through each other. Neither driver can bump, block or push the other into a wall. Each car reacts to walls independently. Use contrasting outlines to keep both cars visible when they overlap.
- **Rival memory.** Carry the best racing strategy into the next round. The rival adapts that strategy to the current car and course and must earn a new lap time under the new conditions.
- **Rival progression.** The first full 60-second defence against each rival unlocks the next, more capable opponent with higher rewards. Earlier rivals remain available for rematches. Save these unlocks with the career.
- **Rewards.** Earn money based on how long the record survives, with an extra bonus for lasting all 60 seconds.
- **First playtest shop.** Offer stronger brakes, lower wall friction and a harder layout of the same circuit. Players can spend earnings on the car or change the course both drivers have to master.
- **Equal equipment.** Every upgrade applies equally to both drivers. They face the same circuit and obstacles. The player can practice the new setup for as long as they choose before releasing the AI.
- **Saved progress.** Keep purchases, unlocked layouts, unspent money and the rival's best strategy through losses and across sessions. Let the player start fresh by choice.

## Ideas to try

The wider game could add speed upgrades and obstacles after the first shop has been tested.

The Racing Lab already supports car settings, wall physics and ghost races. Try tightening one familiar corner so players can see how their purchases affect their braking point or wall contact. Check whether players want another attempt and whether the purchase changes how they drive.

The [line planner](line_driver.py) follows the track centerline and has no way to plan around a new barrier. A first obstacle could be a tested chicane that changes the centerline and gates together. Check that the rival can complete the course before offering it as a purchase.

## What the simulator can do

The original circuit 923 recordings include three different drivers whose first laps took 8.68, 7.88 and 7.65 seconds from the same grid start. Use these as a starting point for difficulty testing. Check that beginners can defend against the first rival and that the next one is harder on both layouts.

The [planner](rivals.py) already tries six candidate plans per round and keeps strong results. On this PC, one round took 0.22–0.58 seconds across 12 trials on circuits 923 and 934. These CPU timings cover the existing two-lap rolling previews after loading each track. They exclude rendering and extra checks. The search uses no GPU training.

**Proposal.** Test two candidate strategies per lap for Rookie, four for Apex and six for Ricochet. Keep the current line if none improves it. Check that the search fits within a lap on slower computers.

The original ghost race already advances the player and a recorded rival on the same clock. Reuse that timing approach for the live rival.

## Proposed playtest checks

- Watch a new player set a time, release Rookie and explain the comeback rules without coaching. See whether they choose another round and change their driving after a purchase.
- Check that a player can beat each rival, unlock the next one where applicable and resume a saved career. Measure frame times with the rival learning in the background, targeting 60 FPS on the development PC.

## Proposed development roadmap

Each stage ends with a playable build. The checks below are targets for development. The first three stages test whether the chase is enjoyable before adding a shop and a saved career.

### V3.0 · Drive and defend a record

Start a separate game mode alongside the Racing Lab. Use circuit 923 as the first course. Reuse the [driving controls and camera](game.py), [car and gate logic](car.py) and [wall response](wall_contact.py). Start with a single rival running a fixed strategy so a tester can play a complete timed round.

- **Build.** Allow unlimited practice, show the best valid lap and enable Release AI after the first valid lap. Keep the player moving and launch the rival from rest. Show both times, the lead and the countdown. Offer an immediate retry.
- **Timing risk.** The replay viewer advances once per frame. Run physics at 60 fixed steps per second independently of drawing. Count 3,600 active defence steps. Compare lap times in whole simulation steps and let the record holder keep ties.
- **Playable check.** Set a lap, keep driving after release and improve it. Verify that a valid wall scrape counts, a skipped gate prevents a lap and the same recorded inputs produce the same result at 30 and 60 rendered frames per second.
- **Overlap check.** Drive both cars along the same line at the same time, including through a wall rebound. Compare each car's path, gate crossings and lap time with its solo run. They must match exactly.

### V3.1 · Teach the three rivals during play

Turn the [existing search](rivals.py) into a series of small batches. Carry forward the best strategies and random generator state. Run the active rival's search in a background CPU worker. Make all three rivals selectable for testing until career unlocks arrive.

- **Build.** Give Rookie conservative braking choices, Apex wider freedom to find clean lines, and Ricochet the option to try rebounds. Start with two, four and six candidates per lap respectively. Compare candidates from a common starting state. Only a visible, valid lap can set a record.
- **Performance risk.** Apply a ready plan only at the finish line. Keep driving the current line if the search runs late or finds no improvement. Discard results from an old round or setup. Record late searches, frame times and control response.
- **Playable check.** Watch each rival improve over several laps. Verify that a plan change preserves motion and that an intentionally slow search never stalls steering. Have a new player try Rookie before deciding the final difficulty.

### V3.2 · Watch, lose the lead and fight back

Use explicit game states for practice, active defence, spectating, comeback and results. Store the target, remaining defence time, earnings and allowed laps when a record falls. Show the current state and laps remaining on screen.

- **Build.** Apply the agreed comeback rules for active drivers and spectators. Keep the AI's next plan pending until a player reclaims the record. Require the rival to demonstrate a fresh lap after a comeback.
- **Timing risk.** Score crossings before declaring victory on the last tick. A rival record on that tick triggers Last Chance. Cap background work while the target is frozen so waiting gives the AI no extra search budget.
- **Playable check.** Break the record with three seconds remaining in each mode. Check that the warm-up never scores, losing pays only banked earnings, and a successful comeback resumes with three seconds left. Repeat at the deadline and verify a single payout.

### V3.3 · Spend earnings and change the course

Show a round summary with time defended, base earnings, the rival reward rate and the survival bonus. Let players buy better brakes, lower wall friction or a harder version of the circuit. Show what each purchase changes for both drivers before confirming it.

- **Build.** Lock the same setup for both cars during a challenge. Keep personal records by layout and setup. After a change, let the player practice again and have the rival retest its previous strategy.
- **Balance risk.** A difficult turn might stop the AI completely. Validate both layouts and all four combinations of the two car upgrades with every rival. Adjust a layout that leaves a rival without a usable line.
- **Playable check.** Earn money from a loss, make a purchase and try a new line. Verify that the balance changes once, both cars receive the upgrade and laps from a different setup cannot win the new challenge.

### V3.4 · Complete and resume a career

Connect the rival selection screen to the unlock rules. Save money, purchases, records, unlocked opponents, layouts and each rival's learned parameters in a versioned local career file.

- **Build.** Save after results and purchases using a temporary file and an atomic replacement. Offer Continue, rematches and a confirmed fresh start. Keep the Racing Lab's data separate.
- **Progress risk.** Prevent a second payout when a result screen reopens. Recover from an interrupted save using a valid backup.
- **Playable check.** Beat Rookie, restart, buy an upgrade and challenge Apex. Lose, reload and check the money and both rivals' memories. Unlock and defeat Ricochet, then verify rematches and a fresh start.

### V3.5 · Make the game easy to learn and test

Finish the menus, first-run instructions, camera, race display and sound effects. Pair audio cues with visible signals for release, lead changes, Last Chance and victory.

- **Build.** Provide a simple launcher, a mute control and clear routes from results to retry, shop or rival selection. Keep the existing lab available for reproducing issues.
- **Playtest risk.** A technically competitive rival can still feel unfair. Watch where new players lose track of the target, misunderstand a reward or stop trying.
- **Playable check.** Ask a new tester to play without coaching and a practiced tester to challenge Ricochet. Record voluntary retries, wins, comeback attempts, purchases and frame times during learning. Use the findings to tune difficulty and prices before expanding the game.

