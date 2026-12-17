import json
import warnings
from pathlib import Path
import numpy as np

from neural_network import NeuralNetwork
from physics import STANDARD, LEGACY, CarPhysics
from configs import (
    NETWORK_SHAPE,
    POPULATION_SIZE,
    MUTATION_RATE,
    MUTATION_STRENGTH,
    FIXED_DT,
    MAX_STEPS
)


class ModelManager:

    def __init__(self, track_data):
        module_name = getattr(track_data, "__name__", None)
        if not module_name:
            raise TypeError("track_data must be an imported track module")

        self.track_name = module_name.rsplit(".", 1)[-1]
        self.project_dir = Path(__file__).resolve().parent
        self.models_dir = self.project_dir / "models" / self.track_name
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.records_path = self.models_dir / "records.json"
        self.fitness_model_path = self.models_dir / "fitness_model.npz"
        self.fastest_lap_model_path = self.models_dir / "fastest_lap_model.npz"
        self.checkpoint_path = self.models_dir / "checkpoint.npz"
        self.records = self.load_records()

    def load_records(self) -> dict[str, float | int | None]:

        defaults: dict[str, float | int | None] = {
            "best_fitness": None,
            "best_fitness_generation": None,
            "fastest_lap": None,
            "fastest_lap_generation": None
        }

        if not self.records_path.exists():
            return defaults

        content = self.records_path.read_text(encoding="utf-8")

        if not content.strip():
            if self.fitness_model_path.exists() or self.fastest_lap_model_path.exists():
                raise ValueError("Empty records file with existing saved models.")

            return defaults

        records = json.loads(content)

        if not isinstance(records, dict):
            raise ValueError(f"Invalid records file: {self.records_path}")

        return records

    def save_records(self):
        with self.records_path.open("w", encoding="utf-8") as records_file:
            json.dump(self.records, records_file, indent=4)

    def evaluate_generation(self, population, generation):

        if not population:
            return self.records

        updated = False

        # Find highest fitness
        best_vehicle, best_brain = max(
            population,
            key=lambda pair: pair[0].fitness
        )

        best_fitness = float(best_vehicle.fitness)
        previous_fitness = self.records.get("best_fitness")

        if previous_fitness is None or best_fitness > previous_fitness:

            best_brain.save(self.fitness_model_path)

            self.records["best_fitness"] = best_fitness
            self.records["best_fitness_generation"] = generation

            updated = True

            print(f"NEW FITNESS RECORD: {best_fitness:.2f}")

        # Find fastest completed lap
        lap_records = [
            (float(vehicle.best_lap), brain)
            for vehicle, brain in population
            if vehicle.best_lap is not None
        ]

        if lap_records:

            fastest_lap, fastest_brain = min(
                lap_records,
                key=lambda record: record[0]
            )

            previous_lap = self.records.get("fastest_lap")

            if previous_lap is None or fastest_lap < previous_lap:

                fastest_brain.save(self.fastest_lap_model_path)

                self.records["fastest_lap"] = fastest_lap
                self.records["fastest_lap_generation"] = generation

                updated = True

                print(f"NEW LAP RECORD: {fastest_lap:.2f}s")

        # Write records only when something changes
        if updated:
            self.save_records()

        return self.records
    def save_checkpoint(self, brain_batch, generation, rng):

        data = {
            "generation": generation,
            "layer_sizes": np.asarray(NETWORK_SHAPE),
            "population_size": len(brain_batch.weights[0]),
            "rng_state": json.dumps(rng.bit_generator.state),
            "track_name": self.track_name,
            "physics": STANDARD.metadata(),
            "mutation_rate": MUTATION_RATE,
            "mutation_strength": MUTATION_STRENGTH,
            "fixed_dt": FIXED_DT,
            "max_steps": MAX_STEPS
        }

        for index, (weights, biases) in enumerate(
            zip(brain_batch.weights, brain_batch.biases, strict=True)
        ):
            data[f"weights_{index}"] = weights
            data[f"biases_{index}"] = biases

        temporary_path = self.checkpoint_path.with_suffix(".tmp")

        with temporary_path.open("wb") as file:
            np.savez(file, **data)

        temporary_path.replace(self.checkpoint_path)
    def load_checkpoint(self, rng):
        if not self.checkpoint_path.exists():
            return None

        with np.load(self.checkpoint_path, allow_pickle=False) as checkpoint:
            generation = int(checkpoint["generation"].item())
            population_size = int(checkpoint["population_size"].item())
            layer_sizes = checkpoint["layer_sizes"].tolist()
            track_name = checkpoint["track_name"].item()
            physics = (CarPhysics(**json.loads(checkpoint["physics"].item()))
                       if "physics" in checkpoint else LEGACY)
            if physics != STANDARD:
                raise ValueError("Car physics changed since the evolution checkpoint.")

            if track_name != self.track_name:
                raise ValueError(
                    f"Checkpoint track {track_name!r} does not match "
                    f"{self.track_name!r}"
                )
            if layer_sizes != NETWORK_SHAPE:
                raise ValueError(
                    f"Checkpoint architecture {layer_sizes} does not match "
                    f"{NETWORK_SHAPE}"
                )

            if population_size != POPULATION_SIZE:
                raise ValueError(
                    f"Checkpoint population {population_size} does not match "
                    f"configured population {POPULATION_SIZE}"
                )

            settings = {
                "mutation_rate": MUTATION_RATE,
                "mutation_strength": MUTATION_STRENGTH,
                "fixed_dt": FIXED_DT,
                "max_steps": MAX_STEPS,
            }
            for key, configured in settings.items():
                saved = checkpoint[key].item() if key in checkpoint else None
                if saved != configured:
                    warnings.warn(
                        f"Checkpoint {key} was {saved!r}. Resuming with {configured!r}.",
                        stacklevel=2,
                    )

            all_weights = []
            all_biases = []
            for i, (inputs, outputs) in enumerate(
                zip(layer_sizes, layer_sizes[1:])
            ):
                weights = checkpoint[f"weights_{i}"]
                biases = checkpoint[f"biases_{i}"]

                expected_weights_shape = (population_size, outputs, inputs)
                expected_biases_shape = (population_size, outputs)
                if weights.shape != expected_weights_shape:
                    raise ValueError(
                        f"Checkpoint layer {i} weights have shape "
                        f"{weights.shape}; expected {expected_weights_shape}"
                    )
                if biases.shape != expected_biases_shape:
                    raise ValueError(
                        f"Checkpoint layer {i} biases have shape "
                        f"{biases.shape}; expected {expected_biases_shape}"
                    )

                all_weights.append(weights.copy())
                all_biases.append(biases.copy())

            state = json.loads(checkpoint["rng_state"].item())

        brains = []

        for i in range(population_size):
            brain = NeuralNetwork.__new__(NeuralNetwork)
            brain.layer_sizes = layer_sizes.copy()
            brain.weights = [layer[i].copy() for layer in all_weights]
            brain.biases = [layer[i].copy() for layer in all_biases]
            brains.append(brain)

        rng.bit_generator.state = state
        return brains, generation




            
