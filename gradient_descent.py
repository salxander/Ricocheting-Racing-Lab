import numpy as np


def forward(inputs, W1, b1, W2, b2):
    # Calculate hidden activations
    hidden = np.tanh(np.dot(inputs, W1) + b1)


    # Calculate output predictions
    predictions = np.tanh(np.dot(hidden, W2) + b2)
      # Apply tanh activation to predictions


    return hidden, predictions


def mean_squared_error(predictions, targets):
    return np.mean((predictions - targets) ** 2)


def backward(inputs, targets, hidden, predictions, W2):

    # Output layer (tanh activation)
    output_delta = (
        2 * (predictions - targets) * (1 - predictions**2)
        / predictions.size
    )

    dW2 = hidden.T @ output_delta
    db2 = np.sum(output_delta, axis=0)

    # Propagate error into hidden layer
    hidden_delta = (output_delta @ W2.T) * (1 - hidden**2)

    dW1 = inputs.T @ hidden_delta
    db1 = np.sum(hidden_delta, axis=0)

    return dW1, db1, dW2, db2

def train(inputs, targets, W1, b1, W2, b2, learning_rate, epochs):

    for _ in range(epochs):
        hidden, predictions = forward(inputs, W1, b1, W2, b2)

        dW1, db1, dW2, db2 = backward(
            inputs, targets, hidden, predictions, W2
        )

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    return W1, b1, W2, b2


def main():
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)

    x = np.linspace(-2, 2, 100).reshape(-1, 1)

    inputs = np.hstack((np.sin(x), np.cos(x)))
    targets = np.sin(3 * x)


    # Hyperparameters
    hidden_size = 64
    learning_rate = 0.05
    epochs = 30000

    input_size = inputs.shape[1]
    output_size = targets.shape[1]

    # Initialize parameters
    W1 = rng.uniform(-1, 1, (input_size, hidden_size))
    W2 = rng.uniform(-1, 1, (hidden_size, output_size))

    b1 = rng.uniform(-1, 1, hidden_size)
    b2 = np.zeros(output_size)

    # Initial forward pass
    hidden, predictions = forward(
        inputs, W1, b1, W2, b2
    )


    # Test forward propagation
    assert hidden.shape == (len(inputs), hidden_size)
    assert predictions.shape == targets.shape

    # Test backpropagation
    dW1, db1, dW2, db2 = backward(
        inputs, targets, hidden, predictions, W2
    )

    assert dW1.shape == W1.shape
    assert db1.shape == b1.shape
    assert dW2.shape == W2.shape
    assert db2.shape == b2.shape

    print("Gradient shapes correct!")
    print("Initial biases:", b1[:5])

    # Train network
    trained_parameters = train(
        inputs,
        targets,
        W1, b1,
        W2, b2,
        learning_rate,
        epochs
    )

    # Evaluate trained network
    _, trained_predictions = forward(
        inputs, *trained_parameters
    )

    trained_mse = mean_squared_error(
        trained_predictions, targets
    )

    test_x = np.linspace(-5, 5, 1000).reshape(-1, 1)

    test_inputs = np.hstack((np.sin(test_x), np.cos(test_x)))
    test_targets = np.sin(3 * test_x)

    _, test_predictions = forward(
        test_inputs, *trained_parameters
    )

    inside = np.abs(test_x) <= 2
    outside = np.abs(test_x) > 2

    inside_mse = mean_squared_error(
        test_predictions[inside],
        test_targets[inside]
    )

    outside_mse = mean_squared_error(
        test_predictions[outside],
        test_targets[outside]
    )


    print("Inside MSE:", inside_mse)
    print("Outside MSE:", outside_mse)
    print(f"Trained MSE: {trained_mse:.8f}")

        # Visualize results
    plt.figure(figsize=(12, 6))

    plt.plot(test_x, test_targets,
            color="black", label="Target")

    plt.plot(test_x, test_predictions,
            color="blue", label="Prediction")

    plt.axvspan(-2, 2, color="green", alpha=0.12,
                label="Training region")

    plt.axvline(-2, color="gray", linestyle="--")
    plt.axvline(2, color="gray", linestyle="--")

    plt.title("Neural Network Generalization")
    plt.xlabel("Input")
    plt.ylabel("Output")
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    main()
