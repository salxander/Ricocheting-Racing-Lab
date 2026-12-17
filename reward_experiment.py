
from configs import PROGRESS_REWARD, CHECKPOINT_REWARD, TIME_PENALTY, COLLISION_PENALTY, LAP_REWARD

def calculate_reward(
    previous_progress,
    current_progress,
    checkpoint_crossed,
    lap_completed,
    dt,
    *, crashed=False,
):
    progress_delta = current_progress - previous_progress

    return (
        PROGRESS_REWARD * progress_delta
        + CHECKPOINT_REWARD * checkpoint_crossed
        + LAP_REWARD * lap_completed
        - TIME_PENALTY * dt
        - COLLISION_PENALTY * crashed
    )
def calculate_returns(rewards, gamma):
    returns = [0.0] * len(rewards)
    discounted_sum = 0
    for i in range(len(rewards)-1, -1, -1):
        discounted_sum = rewards[i] + gamma * discounted_sum
        returns[i] =  discounted_sum   

    return returns


def discounted_return(rewards, gamma):
    return sum(
        reward * gamma ** i
        for i, reward in enumerate(rewards)
    )
def calculate_advantages(returns, values):
    retuns = np.asarray(returns)
    values = np.asarray(values)

    if retuns.shape != values.shape:
        raise ValueError("returns and values must have the same shape")
    return returns - values

def mean_squared_error(predictions, targets):
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have the same shape"
        )

    if predictions.size == 0:
        raise ValueError("Inputs cannot be empty")

    return float(np.mean(np.square(predictions - targets)))



    



    

import numpy as np
import math
def main():

    assert math.isclose(
        discounted_return([1, 2, 3], 0),
        1
    )

    assert math.isclose(
        discounted_return([1, 2, 3], 0.5),
        2.75
    )

    assert math.isclose(
        discounted_return([1, 2, 3, 4, 5], 0.9),
        11.4265
    )

    assert math.isclose(
        discounted_return([], 0.99),
        0
    )
    assert np.allclose(
        calculate_returns([1, 2, 3], 1),
        [6, 5, 3]
    )

    assert np.allclose(
        calculate_returns([1, 2, 3], 0),
        [1, 2, 3]
    )

    assert np.allclose(
        calculate_returns([1, 2, 3], 0.5),
        [2.75, 3.5, 3]
    )

    assert np.allclose(
        calculate_returns([1, 2, -1, 1, 10], 0.9),
        [9.28, 9.2, 8, 10, 10]
    )

    assert np.allclose(
        calculate_returns([], 0.99),
        []
    )

    assert np.allclose(
        calculate_returns([-1, -1, -1, 100], 0.9),
        [70.19, 79.1, 89, 100]
    )
    assert np.allclose(
        calculate_advantages(
            [30, 50, 100],
            [40, 40, 80]
        ),
        [-10, 10, 20]
    )

    assert np.allclose(
        calculate_advantages(
            [-10, -20, -30],
            [-20, -20, -10]
        ),
        [10, 0, -20]
    )

    assert np.allclose(
        calculate_advantages(
            [100, 100, 100],
            [100, 100, 100]
        ),
        [0, 0, 0]
    )
    assert math.isclose(
        mean_squared_error(
            [1, 2, 3],
            [1, 2, 3]
        ),
        0
    )

    assert math.isclose(
        mean_squared_error(
            [40, 60],
            [50, 50]
        ),
        100
    )

    assert math.isclose(
        mean_squared_error(
            [1, 2, 3],
            [2, 4, 6]
        ),
        14 / 3
    )

    assert math.isclose(
        mean_squared_error(
            [-5, 5],
            [5, -5]
        ),
        100
    )

    print("All advantage and loss tests passed!")
    print("All returns tests passed!")
    print("All reward tests passed!")

if __name__ == "__main__":
    main()






