# Building a driver by evolving weights

[Project index](README.md) · [Generation measurements](BENCHMARKS.md) · [From gradients to PPO](PPO.md)

## 1. Make the car and track measurable

The first task was to make the same action produce the same motion whether a window was open or closed. [Car.update](car.py) advances a fixed 1/60 second. Positive throttle adds up to 300 px/s², negative throttle brakes at up to 500 px/s², and exactly zero throttle applies 75 px/s² of drag. Speed stays between 0 and 600 px/s.

For steering input $s$, the front-wheel angle is $15s$ degrees. The bicycle model gives a yaw rate $v\tan(\delta)/30$ in radians per second. At positive speed, the magnitude is capped at $1300/v$. Integrate that rate, then move by $(v\cos\theta,-v\sin\theta)\Delta t$. The minus sign accounts for screen coordinates increasing downward.

**Why this mattered.** A driver travelling at 593 px/s needs at least $593^2/1300 = 270.5$ pixels of turning radius. At 450 px/s the same bound is 155.8 pixels. A larger steering command cannot overcome the acceleration limit. That constraint later explained a second-lap failure.

**Check.** With full throttle from rest, the first step adds 5 px/s. The measured normalized speed was 0.00833333. Driving straight on the figure eight hit a wall on step 59. These are current regression checks. No earlier straight-line log survived.

**Math and CS** · Trigonometry, units, numerical integration, state updates and separating simulation time from rendering time.

## 2. Turn a polygon track into sensor inputs

[Track](track.py) converts the [figure eight](tracks/figure_eight.py) and [oval](tracks/oval.py) into wall segments. Each car casts 12 rays, 30° apart, each 600 pixels long. For ray origin $p$, vector $r$, wall origin $q$ and vector $s$, solve $p+tr=q+us$.

$$
t=\frac{(q-p)\times s}{r\times s},\qquad
u=\frac{(q-p)\times r}{r\times s}
$$

[Geometry](geometry.py) ignores nearly parallel pairs, keeps intersections with both parameters in [0,1] and selects the smallest valid $t$. A miss returns 1. The thirteenth input is speed divided by 600. The network can now tell a nearby wall from open road, but identical views at the central crossing can still correspond to different destinations.

The scalar collision check rejects distant walls before testing car edges. The population implementation rotates each wall into the car's local frame and tests overlap on the car's two axes and the wall normal. Separation on any one axis rules out a hit.

**Check.** At the common starting pose, all 500 scalar observation vectors matched the batched ones with maximum absolute error 0. This is a numerical check at one pose. There is no historical timing baseline from which to claim a speedup.

**Math and CS** · Cross products, coordinate transforms, separating axes and NumPy broadcasting. A batch of $N$ cars and $W$ walls requires $12NW$ ray-wall comparisons. Vectorization moves the inner loops into array operations and increases temporary memory use.

**Performance pass.** For 500 cars and 28 walls, each full intersection array contained 168,000 values. [Processing 32 cars at a time](geometry.py) reduces that peak to 10,752 values per array while still testing every ray against every wall. The track also stores each gate midpoint and the distance from its predecessor. Only the distance from the moving car to the next gate needs recalculating. All 58 recorded generations matched after these changes. See the [timing results](BENCHMARKS.md#training-performance).

## 3. Give each car a small neural controller

[NeuralNetwork](neural_network.py) initializes weights and biases uniformly in [−1,1]. Each layer computes $a'=\tanh(aW^T+b)$. The 13 → 12 → 8 → 2 architecture uses $(13+1)12+(12+1)8+(8+1)2=290$ parameters. Its two outputs are signed throttle and steering.

A population carries 145,000 parameters. [update_population](main.py) gathers only active cars, keeps their original indices to retrieve the matching weights, evaluates all networks and writes actions back in order. A stationary car requesting no positive throttle is retired. A collision ends a drive before checkpoint credit.

**Check.** Seed 42 gave zero maximum absolute difference between batched and individual actions for the 500 initial networks. In generation 1, the leader crossed two gates and no driver completed a lap.

**Math and CS** · Matrix dimensions, nonlinear functions, data layout, sparse active indices and testing two implementations against each other.

## 4. Define progress before selecting parents

Each move is tested against the next required checkpoint. Crossing the last gate wraps its index to zero and increments the lap count. Let $G$ be the count of passed gates over all laps, $d$ the distance to the target midpoint and $D$ the distance between the previous and target midpoints.

$$
F=1000\left(G+\operatorname{clip}(1-d/D,0,1)\right)
$$

[Car.calculate_fitness](car.py) supplies fractional credit between gates. The generation loop retains the highest value attained by each car. A car can lead after crashing, which is why survival is measured separately. The figure eight has ten gates per lap and the oval has eight. Raw scores across tracks have different meanings.

**Check.** Generation 9 produced a 7.15 s lap but no survivor. Generation 21 produced the first driver to finish two laps and stay alive for all 1,200 steps. The gap between these events exposed the difference between progress and endurance.

**Math and CS** · Distance, clipping, modular arithmetic, finite-state machines and the effect of an objective function on selection.

## 5. Evolve a population of 500

At the end of 20 seconds or when no car remains active, [create_next_generation](main.py) sorts by peak fitness.

1. Deep-copy the ten leaders without mutation.
2. Draw a parent uniformly from the top ten for each of 485 children. Make an independent copy.
3. With probability 0.10 per parameter, add Gaussian noise with standard deviation 0.15. A child receives 29 changes on average.
4. Add five newly initialized controllers. Reset every vehicle and run the next generation.

Copying matters because mutating a shared array would also change an elite. The saved population contains the next generation, layer shapes, track, simulation settings and NumPy generator state. [ModelManager](model_manager.py) rejects incompatible populations, architectures and tracks. It warns about changed mutation or timing settings. Separate files preserve peak fitness and fastest lap.

**Check.** In the fresh 58-generation run the best fitness climbed from 2,633.32 to 34,607.09. Only 17 of the last 500 drivers met the clean two-lap criterion. A strong leader does not describe the whole population. The generation-58 peak and generation-57 lap record match both archived V2 records. [Full history and archived driver retests](BENCHMARKS.md).

**Math and CS** · Order statistics, Bernoulli masks, Gaussian perturbations, exploration, deep copies, pseudo-random generators and checkpoint serialization.
