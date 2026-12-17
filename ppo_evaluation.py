"""Stationary, deterministic PPO evaluation shared by training and benchmarking."""
from statistics import median

import configs as cfg


DEVELOPMENT_STARTS = ((0, 0), (-5, 0), (5, 0), (0, -10), (0, 10))
EVAL_INTERVAL = 10
TRACE_COLUMNS = (
    "threshold", "angle_deg", "offset_y", "step", "lap", "target_gate",
    "x", "y", "speed", "heading_deg", "requested_throttle", "applied_throttle",
    "steering", "crossed_gate", "laps_completed", "crashed", "timeout",
)


def episode(model, env, angle, dy, threshold=0, trace=None):
    """Run to collision or timeout. Only the benchmark passes a throttle limit."""
    env.reset()
    car = env.car
    car.angle += angle
    car.y += dy
    car.previous_position = (car.x, car.y)
    if env.track.check_collision(car):
        raise ValueError(f"Invalid start at {angle} degrees, y offset {dy}")
    env.progress = env._progress()
    obs = env._observe()
    overrides = 0
    first_lap = second_lap = None
    while True:
        action, _ = model.predict(obs, deterministic=True)
        throttle, steering = map(float, action)
        applied = throttle
        if threshold and car.speed >= threshold and throttle > 0:
            applied = 0.0
            overrides += 1

        gate = car.next_checkpoint
        if trace is not None:
            before = (threshold, angle, dy, env.steps + 1, car.laps + 1, gate + 1,
                      car.x, car.y, car.speed, car.angle, throttle, applied, steering)
        obs, _, done, timeout, info = env.step((applied, steering))
        crossed = gate != car.next_checkpoint
        if crossed and car.next_checkpoint == 0:
            if car.laps == 1:
                first_lap = env.steps
            elif car.laps == 2:
                second_lap = env.steps
        if trace is not None:
            trace.writerow((*before, crossed, car.laps, info["crashed"], timeout))
        if done or timeout:
            return dict(
                threshold=threshold, angle_deg=angle, offset_y=dy, steps=env.steps,
                laps=car.laps, gates=car.laps * len(env.track.checkpoints) + car.next_checkpoint,
                first_lap_step=first_lap, crashed=info["crashed"], timeout=timeout,
                overrides=overrides, end_x=round(car.x, 2), end_y=round(car.y, 2),
                end_speed=round(car.speed, 2), second_lap_step=second_lap,
            )


def summarize(rows):
    """Require both laps and survival, even if a crash occurs after lap two."""
    finish_steps = [r["second_lap_step"] for r in rows
                    if r["timeout"] and not r["crashed"] and r["second_lap_step"] is not None]
    return dict(
        successes=len(finish_steps),
        median_gates=median(r["gates"] for r in rows),
        crashes=sum(r["crashed"] for r in rows),
        median_two_lap_s=median(finish_steps) * cfg.FIXED_DT if finish_steps else None,
    )


def rank(score):
    """Higher tuples win. Only compare scores on the same set of starts."""
    seconds = score["median_two_lap_s"]
    return (score["successes"], score["median_gates"], -score["crashes"],
            -seconds if seconds is not None else -float("inf"))
