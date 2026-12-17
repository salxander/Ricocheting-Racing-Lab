from typing import Any, cast
import json
from physics import CarPhysics, STANDARD, LEGACY
import numpy as np

from configs import (
    MUTATION_RATE,
    MUTATION_STRENGTH,
    NETWORK_SHAPE,
    WEIGHT_INIT_MAX,
    WEIGHT_INIT_MIN,
)

def neuron(inputs, weights, bias):
    weighted_sum = np.dot(inputs, weights) + bias
    return np.tanh(weighted_sum)


class NeuralNetwork:

    def __init__(self, layer_sizes, rng):
        size = len(layer_sizes)

        self.weights = [rng.uniform(WEIGHT_INIT_MIN, WEIGHT_INIT_MAX, size=(layer_sizes[i + 1], layer_sizes[i])) for i in range(size - 1)] #initialize the weights
        self.biases = [rng.uniform(WEIGHT_INIT_MIN, WEIGHT_INIT_MAX, size=(layer_sizes[i + 1],)) for i in range(size - 1)] #initialize the biases
        self.layer_sizes = list(layer_sizes)

    def copy(self):
        """Copy the parameters without drawing new random numbers."""
        child = self.__class__.__new__(self.__class__)
        child.training_physics = getattr(self, "training_physics", STANDARD)
        child.layer_sizes = self.layer_sizes.copy()
        child.weights = [w.copy() for w in self.weights]
        child.biases = [b.copy() for b in self.biases]
        return child

    def forward(self, inputs):
        activation = np.asarray(inputs, dtype=float)
        for weight, bias in zip(self.weights, self.biases):
            activation = np.tanh(activation @ weight.T + bias)
        return activation
    
    def mutate(self, rng, mutation_rate, mutation_strength):
        for parameter in self.weights + self.biases:
            mask_weights = rng.random(parameter.shape) < mutation_rate
            noise_weights = rng.normal(loc=0, scale=mutation_strength, size=parameter.shape)
            parameter += mask_weights * noise_weights
    @classmethod
    def load(cls, filepath):

        with np.load(filepath, allow_pickle=False) as model:

            # Create an instance without running random initialization
            network = cls.__new__(cls)

            network.layer_sizes = model["layer_sizes"].tolist()
            network.training_physics = (CarPhysics(**json.loads(model["physics"].item()))
                                        if "physics" in model else LEGACY)
            network.weights = []
            network.biases = []

            layers = zip(
                network.layer_sizes,
                network.layer_sizes[1:]
            )

            for i, (inputs, outputs) in enumerate(layers):

                weights = model[f"weights_{i}"]
                biases = model[f"biases_{i}"]

                expected_shape = (outputs, inputs)

                if weights.shape != expected_shape:
                    raise ValueError(
                        f"Layer {i} weights: expected {expected_shape}, "
                        f"received {weights.shape}"
                    )

                if biases.shape != (outputs,):
                    raise ValueError(
                        f"Layer {i} biases: expected {(outputs,)}, "
                        f"received {biases.shape}"
                    )

                network.weights.append(weights)
                network.biases.append(biases)

        return network


    def save(self, filepath):

        data = {
            "layer_sizes": np.asarray(self.layer_sizes),
            "physics": getattr(self, "training_physics", STANDARD).metadata()
        }

        for i, (weights, biases) in enumerate(
            zip(self.weights, self.biases, strict=True)
        ):
            data[f"weights_{i}"] = weights
            data[f"biases_{i}"] = biases

        with open(filepath, "wb") as file:
            np.savez(file, **cast(Any, data))

class NeuralNetworkBatch:

    def __init__(self, brains):

        layer_count = len(brains[0].weights)

        self.weights = []
        self.biases = []
        

        for i in range(layer_count):

            weights = np.stack([
                brain.weights[i]
                for brain in brains
            ])

            biases = np.stack([
                brain.biases[i]
                for brain in brains
            ])

            self.weights.append(weights)
            self.biases.append(biases)

    def forward(self, observations, active_indices):
        activation = np.asarray(observations, dtype=float)
        if isinstance(active_indices, list):
            active_indices = np.asarray(active_indices, dtype=np.intp)
        for weights, biases in zip(self.weights, self.biases):
            activation = (weights[active_indices] @ activation[:, :, None])[:, :, 0]
            activation += biases[active_indices]
            np.tanh(activation, out=activation)

        return activation
    





if __name__ == "__main__":

    rng = np.random.default_rng(42)

    original = NeuralNetwork([13, 12, 8, 2], rng)
    original.mutate(rng, 0.3, 0.5)

    # Save and reload
    original.save("test_model.npz")
    loaded = NeuralNetwork.load("test_model.npz")

    # Verify architecture
    assert original.layer_sizes == loaded.layer_sizes

    # Verify identical and independent parameters
    for a, b in zip(
        original.weights + original.biases,
        loaded.weights + loaded.biases,
        strict=True
    ):
        assert np.array_equal(a, b)
        assert not np.shares_memory(a, b)

    print("Parameter restoration test passed!")

    # Verify identical decisions
    observations = rng.random((100, 13))

    assert np.array_equal(
        original.forward(observations),
        loaded.forward(observations)
    )

    print("Forward propagation test passed!")

    # Verify independent mutation
    loaded.mutate(rng, 1.0, 0.15)

    assert not np.array_equal(
        original.weights[0],
        loaded.weights[0]
    )

    print("Independent mutation test passed!")
    print("All model persistence tests passed!")
