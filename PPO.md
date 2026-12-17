# Building a driver from rewards

[Project index](README.md) · [Evolution](EVOLUTION.md) · [Benchmark tables](BENCHMARKS.md)

## 1. Learn how one parameter update works

Evolution scores whole networks. To understand how a single network can change from experience, [gradient_descent.py](gradient_descent.py) starts with a problem where the right answer is known. Given $(\sin x,\cos x)$, a two-layer tanh network with 64 hidden units predicts $\sin(3x)$. It trains on 100 points from −2 to 2, with seed 42, learning rate 0.05 and 30,000 full-batch updates.

The loss is the mean squared error $L=\sum_i(\hat y_i-y_i)^2/n$. Backpropagation multiplies the derivative $2(\hat y-y)/n$ by the local tanh derivative $1-\hat y^2$. Matrix multiplication by the transposed output weights carries this signal to the hidden units. Each parameter moves by $-\eta\nabla L$. Shape assertions catch incorrect transposes before training.

**Measured again from source.** Training error fell from 1.494956 to 0.005093. On a 1,000-point grid from −5 to 5, MSE was 0.005117 inside the training interval and 0.058366 outside. These are errors on a function approximation exercise. The racing policy starts separately with fresh weights. The gap motivated checking unfamiliar starts.

**Math and CS** · Partial derivatives, chain rule, vectorization, generalization and numerical tests.

## 2. Give the car an environment and a reward

[RacingEnv](racing_env.py) exposes reset and step through Gymnasium. The action is a pair in [−1,1] for throttle and steering. An episode ends at a wall or after 1,200 steps. A crash is terminal. A time limit truncates the trajectory, so the trainer can estimate future value at that boundary.

A figure-eight crossing can look identical on different legs. [DriverEnv](ppo_driver.py) appends the next checkpoint midpoint in the car's frame to the original 13 inputs. For displacement $(d_x,d_y)$ with upward-positive $y$, rotate by the negative heading and normalize.

$$
(f,l)=\frac{(d_x\cos\theta+d_y\sin\theta,\ d_y\cos\theta-d_x\sin\theta)}{\max(300,\sqrt{d_x^2+d_y^2})}
$$

[The reward function](reward_experiment.py) uses $P=F/1000$ for instantaneous gate progress. Each indicator is 1 when its event occurs and 0 otherwise.

$$
r_t=10(P_t-P_{t-1})+10I_{gate}+100I_{lap}-\Delta t-5I_{crash}
$$

The earlier working copy set the collision cost to zero and omitted the crash argument. The archived PPO version passed the flag and subtracted five. On an otherwise identical crash step with frozen progress the formula changes from −0.01667 to −5.01667. This is an arithmetic comparison. There is no matched training run isolating that penalty or the two extra inputs.

**Math and CS** · Reference frames, normalization, state representation, API contracts and mutually exclusive termination conditions.

## 3. Train the actor and critic

[The trainer](ppo_driver.py) uses Stable-Baselines3 PPO on CPU. A separate 15 → 64 → 64 tanh network feeds each head. The actor predicts two action means and learns the spread of its exploration noise. The critic predicts a scalar return. Initial log standard deviation is −0.7 and the throttle bias is 0.45 to encourage forward movement. Evaluation uses deterministic actions.

The return exercise computes $G_t=r_t+\gamma G_{t+1}$ backward. With rewards [1, 2, 3] and discount 0.5, it produces [2.75, 3.5, 3]. In training the library uses generalized advantage estimation. For a nonterminal transition the prediction error is $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$. The advantage combines these errors with weights $(\gamma\lambda)^k$. The project uses $\gamma=0.995$ and $\lambda=0.95$. Episode boundaries stop the recursion.

For the same recorded action, let $q_t$ be its probability density under the updated policy divided by its density under the sampling policy. The clipped actor objective averages

$$
\min(q_t A_t,\operatorname{clip}(q_t,0.8,1.2) A_t).
$$

For positive advantage, raising the ratio from 1.2 to 1.5 gives no further benefit in this term. For negative advantage, the corresponding limit applies in the other direction. The critic learns from squared return errors. PPO applies gradients to minibatches of 64 over ten epochs after each 2,048-step rollout, using a learning rate of 0.0003.

**Check.** The deterministic first evaluation crashed at step 83 with zero gates. Update 59 completed a lap. At update 90 it finished lap two and still crashed. Update 91 completed three laps and survived. [Every update](BENCHMARKS.md) shows why keeping only the last drive can be misleading.

**Math and CS** · Conditional probability, discounted sums, dynamic programming, bias and variance, constrained incentives, minibatches and stochastic optimization.

## 4. Isolate the second-lap failure

On the normal start at update 59, lap one ended at step 482. The driver crashed at 575. Its first-gate speeds on laps one and two were approximately 248 and 593 px/s just after crossing. The pre-action samples were 246 and 588. [Frame telemetry](ppo_evaluation.py) records the pose and controls before advancing physics, followed by crossing and termination flags.

The reference controller suppressed positive throttle whenever pre-step speed reached the test threshold. It preserved steering, braking and the speed observation. The normal 450 px/s run first cut power at step 453, before the finish line, and intervened 145 times. At +5° the first cut was step 445 with 150 interventions. Across the grid, survival rose from 0/15 without assistance to 15/15 at every tested threshold. Changing speed also changes the racing line, so this identifies a useful intervention without establishing one universal safe speed.

**Math and CS** · Quadratic turning-radius bounds, controlled comparisons, event-aligned telemetry and pre-step versus post-step sampling.

## 5. Test rolling starts and select reliable checkpoints

The standing policy trained from rest. The alternative used a seeded 50% chance of starting at a uniformly drawn 300–550 px/s. Reset recalculates the speed input before the first action. The reward, architecture, seed 42 and 204,800-step budget stayed fixed. Both policies were evaluated from rest.

Each update saves the latest policy and checks the fixed-start return. Every tenth update, five unassisted drives use (heading in degrees, vertical offset in pixels) of (0,0), (−5,0), (+5,0), (0,−10) and (0,+10). The [ranking function](ppo_evaluation.py) compares clean two-lap counts, then median gates, then fewer crashes, then less median elapsed time to lap two among successes. Equal scores keep the earlier checkpoint. Time stays missing if none qualify.

The standing policy won on all five development starts at update 100. The rolling policy selected at update 90 failed all five. The rolling policy's highest-return save at update 92 succeeded on 10/15 original starts. The ten-update schedule missed that short-lived improvement. Neither the filename nor a high return guarantees reliable driving.

**Math and CS** · Seeded distributions, medians, lexicographic comparison, sampling frequency, model selection and held-out evaluation.

## 6. Resume and watch a run without changing its trajectory

[Checkpoint code](ppo_driver.py) saves the policy, optimizer, car, observation, episode counters, best scores and Python, NumPy, Torch and environment random states. It writes a pending archive and replaces the destination after the update. Loading checks the track and settings. Legacy saves default to standing starts. The [viewer](training_view.py) samples one live simulation and replays the last attempt, latest deterministic drive and highest-return evaluation seen in the session. A display refresh never advances physics.

[Tests](test_ppo.py) compare continuous 512-step training against 256 steps plus resume and another 256, including rolling resets. The display test compares all policy tensors after 256 steps with and without four panels. The fresh seed-42 control reproduced the entire previous 100-row history byte for byte.

**Final check.** The selected standing policy crossed 36 gates, completing three laps in each of 15 original and 20 held-out drives. Pre-action speeds on the normal run fell from about 514 at lap two's first gate to 452 at its second. All throttle decisions came from the policy. A single training seed and small pose changes on one track limit how far the result generalizes.

**Math and CS** · Serialization, reproducible experiments, file replacement, event loops, regression tests and separating training from evaluation.

## 7. Keep the display responsive during learning

The first viewer redrew inside the environment step callback. When PPO processed a rollout, no new steps arrived for roughly a second. That stopped the window from handling input or advancing replays.

The [viewer](training_view.py) now owns the Pygame event loop on the main thread. A single worker still collects steps, updates the policy, evaluates and saves in that order. A short lock lets the window read the current pose index and completed drives together. It releases the lock before rendering. The static track and labels are drawn once.

At 4×, a replay advances by $\lfloor 4t / \Delta t \rfloor$ recorded steps after $t$ unpaused seconds, where $\Delta t = 1/60$ s. It holds the last frame for a quarter second, then takes the newest completed drive. Fast training can finish multiple attempts in that time. Keeping only the current and newest replay bounds memory use.

For the flat CPU Gaussian policy, the deterministic action is its mean clipped to the action limits. [Evaluation](ppo_evaluation.py) computes that mean directly from the actor. Other policy types use the standard prediction method. Training still samples actions through PPO. When one update earns multiple checkpoint names, all destinations receive the same serialized state.

**Check.** The [timing experiment](BENCHMARKS.md#training-performance) measures redraw gaps separately from training time. A full four-panel run reproduced all 100 history rows and the selected model's weights.

**Math and CS** · Sampling frequency, Gaussian distributions, event scheduling, synchronization and bounded memory.
