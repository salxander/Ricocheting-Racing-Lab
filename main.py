import pygame
import random
import numpy as np

from time import perf_counter
from neural_network import NeuralNetwork, NeuralNetworkBatch
from model_manager import ModelManager

from car import Car
from geometry import batch_observations
from configs import (
    ACTIVE_TRACK,
    DEBUG,
    ELITE_COLOR,
    ELITE_COUNT,
    FIXED_DT,
    FPS,
    MAX_STEPS,
    MUTATION_RATE,
    MUTATION_STRENGTH,
    NEWCOMER_COLOR,
    NEWCOMER_COUNT,
    NETWORK_SHAPE,
    OFFSPRING_COLOR,
    PARENT_COUNT,
    POPULATION_SIZE,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    SENSOR_ANGLES,
    SENSOR_LENGTH,
    MAX_SPEED,
    TRAINING_MODE,
    TRAINING_RENDER_FPS,
    RESUME_TRAINING
)
from track import Track


def create_population(track, rng):

    population = []

    for _ in range(POPULATION_SIZE):

        color = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )

        vehicle = Car(
            track.starting_position[0],track.starting_position[1],
            track.starting_angle,
            color
        )

        brain = NeuralNetwork(NETWORK_SHAPE, rng)

        population.append((vehicle, brain))

    return population

def create_next_generation(ranked_population, track, rng):
    next_population = []
    elites = ranked_population[:ELITE_COUNT]
    for elite in elites:
        elite_vehicle = Car(
            track.starting_position[0], track.starting_position[1],
            track.starting_angle,
            ELITE_COLOR
        )
        elite_brain = elite[1].copy()
        next_population.append((elite_vehicle, elite_brain))

    parents = ranked_population[:PARENT_COUNT]
    offspring_count = POPULATION_SIZE - ELITE_COUNT - NEWCOMER_COUNT
    for _ in range(offspring_count):
        index = rng.integers(0, len(parents))
        _, parent_brain = parents[index]

        child_brain = parent_brain.copy()
        child_brain.mutate(rng, MUTATION_RATE, MUTATION_STRENGTH)
        child_vehicle = Car(
            track.starting_position[0], track.starting_position[1],
            track.starting_angle, OFFSPRING_COLOR
        )
        next_population.append((child_vehicle, child_brain))

    for _ in range(NEWCOMER_COUNT):
        newcomer_brain = NeuralNetwork(NETWORK_SHAPE, rng)
        newcomer_car = Car(
            track.starting_position[0], track.starting_position[1],
            track.starting_angle, NEWCOMER_COLOR
        )
        next_population.append((newcomer_car, newcomer_brain))

    return next_population

def update_player(player, track, dt):

    keys = pygame.key.get_pressed()

    throttle = int(keys[pygame.K_w]) - int(keys[pygame.K_s])
    steering = int(keys[pygame.K_a]) - int(keys[pygame.K_d])

    player.update(throttle, steering, dt)


    if track.check_collision(player):

        player.reset(
            *track.starting_position,
            track.starting_angle
        )

    elif player.check_checkpoint(track.checkpoints):

        if player.next_checkpoint == 0:

            print(
                f"Lap {player.laps} completed in "
                f"{player.last_lap_time:.2f} seconds"
            )

            print(
                f"Personal best: {player.best_lap:.2f} seconds"
            )

def update_population(population, track, dt, brain_batch, *, speed_scale=MAX_SPEED):

    active_indices = [
        i for i, (vehicle, _) in enumerate(population)
        if vehicle.alive
    ]

    if not active_indices:
        return 0, 0

    vehicles = [
        population[i][0]
        for i in active_indices
    ]

    # Batched sensor calculations
    observations = batch_observations(
        vehicles,
        track.wall_array,
        SENSOR_ANGLES,
        SENSOR_LENGTH,
        speed_scale
    )
    if vehicles[0].physics.max_speed > speed_scale:
        np.minimum(observations[:, -1], 1.0, out=observations[:, -1])

    # Batched neural network calculations
    indices = slice(None) if len(vehicles) == len(population) else active_indices
    outputs = brain_batch.forward(observations, indices)

    # Update vehicle physics
    # Physics uses Python floats. Convert the whole batch once.
    for vehicle, (throttle, steering) in zip(vehicles, outputs.tolist()):

        if vehicle.speed == 0 and throttle <= 0:
            vehicle.alive = False
            continue

        vehicle.update(throttle, steering, dt)

    # Calculate collisions simultaneously
    collisions = track.batch_collisions(
        vehicles,
        vehicles[0].physics.length,
        vehicles[0].physics.width
    )
    # Count surviving drivers while processing results.
    survivors = 0
    for vehicle, collision in zip(vehicles, collisions):

        if not vehicle.alive:
            continue

        if collision:
            vehicle.alive = False
            continue

        survivors += 1
        vehicle.check_checkpoint(track.checkpoints)

        current_fitness = vehicle.calculate_fitness(track.checkpoints, track.gate_geometry)

        vehicle.fitness = max(
            vehicle.fitness,
            current_fitness
        )

    return len(vehicles), survivors


def draw_debug(screen, vehicle, track):

    from wall_contact import body_of
    a, b, radius = body_of(vehicle)
    for end in (a,b):
        pygame.draw.circle(screen, (255, 255, 0), end, radius, 1)
    if a != b:
        side = (b-a).normalize().rotate(90)*radius
        for offset in (side,-side):
            pygame.draw.line(screen, (255,255,0), a+offset,b+offset)

    # Draw sensors
    sensors = vehicle.get_sensors(track.walls)

    for angle, distance, point in sensors:

        if distance < 50:
            color = (255, 0, 0)

        elif distance < 150:
            color = (255, 255, 0)

        else:
            color = (0, 255, 0)

        pygame.draw.line(
            screen,
            color,
            (vehicle.x, vehicle.y),
            point,
            1
        )

        pygame.draw.circle(screen, color, point, 4)

def draw_game(screen, track, player, population,
              font, generation_step, generation):

    track.draw(screen)

    # Sample one in five live drivers, always including the first survivor.
    for i, (vehicle, _) in enumerate(population):
        if i % 5 == 0 and vehicle.alive:
            vehicle.draw(screen)

    if player is not None:
        player.draw(screen)
        if DEBUG:
            draw_debug(screen, player, track)

    # Calculate population statistics
    alive_count = sum(
        vehicle.alive for vehicle, _ in population
    )

    best_fitness = max(
        vehicle.fitness for vehicle, _ in population
    )

    simulation_time = generation_step * FIXED_DT

    best = min((v.best_lap for v, _ in population if v.best_lap is not None),
               default=None)
    statistics = [
        f"Generation: {generation}",
        f"Alive: {alive_count}/{len(population)}",
        f"Time: {simulation_time:.2f} s",
        f"Best fitness: {best_fitness:.2f}",
        "Best AI lap: --" if best is None else f"Best AI lap: {best:.2f}s",
    ]
    if player is not None:
        statistics.extend([
            f"Player speed: {player.speed:.1f}",
            f"Player laps: {player.laps}",
            f"Checkpoints: {player.next_checkpoint}/{len(track.checkpoints)}",
        ])

    for i,text in enumerate(statistics):
        label = font.render(
            text,
            True,
            (255, 255, 255)
        )

        screen.blit(label, (370, 250 + i * 27))

    pygame.display.flip()


def print_results(population, generation_number):

    ranked_population = sorted(
        population,
        key=lambda pair: pair[0].fitness,
        reverse=True
    )

    scores = [
        vehicle.fitness for vehicle, _ in population
    ]

    survivors = sum(
        vehicle.alive for vehicle, _ in population
    )

    reached_checkpoint = sum(
        vehicle.next_checkpoint > 0 or vehicle.laps > 0
        for vehicle, _ in population
    )

    completed_lap = sum(
        vehicle.laps > 0 for vehicle, _ in population
    )

    best_laps = [
        vehicle.best_lap
        for vehicle, _ in population
        if vehicle.best_lap is not None
    ]
    best_lap = min(best_laps, default=None)

    print(f"\nGENERATION {generation_number} RESULTS")
    print("-" * 35)
    if best_lap is None:
        print("Best lap time: N/A (no completed laps)")
    else:
        print(f"Best lap time: {best_lap:.2f}s")
    print(f"Population: {len(population)}")
    print(f"Survivors: {survivors}")
    print(f"Highest fitness: {np.max(scores):.2f}")
    print(f"Average fitness: {np.mean(scores):.2f}")
    print(f"Median fitness: {np.median(scores):.2f}")
    print(f"Lowest fitness: {np.min(scores):.2f}")
    print(f"Reached first checkpoint: {reached_checkpoint}")
    print(f"Completed a lap: {completed_lap}")


    print("\nTOP 10 DRIVERS")
    print("-" * 35)

    for rank, (vehicle, _) in enumerate(
        ranked_population[:10],
        start=1
    ):
        print(f"{rank}. Fitness: {vehicle.fitness:.2f}")

    return ranked_population


def run():
    if TRAINING_MODE not in {"interactive", "accelerated", "headless"}:
        raise ValueError(f"Unknown training mode: {TRAINING_MODE}")
    if TRAINING_MODE == "accelerated" and TRAINING_RENDER_FPS <= 0:
        raise ValueError("TRAINING_RENDER_FPS must be positive")
    if not (0 < PARENT_COUNT <= POPULATION_SIZE and
            0 <= ELITE_COUNT <= POPULATION_SIZE and
            0 <= NEWCOMER_COUNT <= POPULATION_SIZE - ELITE_COUNT):
        raise ValueError("Check population, elite, parent and newcomer counts")

    interactive = TRAINING_MODE == "interactive"
    visible = TRAINING_MODE != "headless"
    # Track's cached background uses Surface.convert(), which needs a display.
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT) if visible else (1, 1))
    font = pygame.font.Font(None, 26) if visible else None
    if visible:
        pygame.display.set_caption(f"AI Racing | {TRAINING_MODE}")
    clock = pygame.time.Clock()
    rng = np.random.default_rng(42)
    random.seed(42)
    track = Track(ACTIVE_TRACK)
    model_manager = ModelManager(ACTIVE_TRACK)
    player = None
    if interactive:
        player = Car(*track.starting_position, track.starting_angle, (0, 255, 0))

    checkpoint = None

    if RESUME_TRAINING:
        checkpoint = model_manager.load_checkpoint(rng)

    if checkpoint is None:

        print("Starting new training session")

        population = create_population(track, rng)
        generation = 1

    else:

        brains, generation = checkpoint

        print(f"Resuming generation {generation}")

        population = []

        for i, brain in enumerate(brains):

            if i < ELITE_COUNT:
                color = ELITE_COLOR

            elif i < POPULATION_SIZE - NEWCOMER_COUNT:
                color = OFFSPRING_COLOR

            else:
                color = NEWCOMER_COLOR

            vehicle = Car(
                *track.starting_position,
                track.starting_angle,
                color
            )

            population.append((vehicle, brain))

    brain_batch = NeuralNetworkBatch(
        [brain for _, brain in population]
    )

    generation_step = 0
    steps = evaluations = frames = 0
    start = perf_counter()
    next_render = start

    while True:
        if interactive:
            clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return

        if interactive:
            update_player(player, track, FIXED_DT)

        evaluated, alive = update_population(population, track, FIXED_DT, brain_batch)
        evaluations += evaluated
        steps += 1
        generation_step += 1

        now = perf_counter()
        if interactive or (visible and now >= next_render):
            draw_game(screen, track, player, population, font, generation_step, generation)
            if not interactive:
                interval = 1 / TRAINING_RENDER_FPS
                next_render += interval
                if next_render <= now:
                    next_render = now + interval
            frames += 1

        if generation_step >= MAX_STEPS or alive == 0:
            ranked = print_results(population, generation)
            model_manager.evaluate_generation(population, generation)
            population = create_next_generation(ranked, track, rng)
            brain_batch = NeuralNetworkBatch([brain for _, brain in population])
            generation += 1
            generation_step = 0
            model_manager.save_checkpoint(brain_batch,generation,rng)

        # Include generation transitions and rendering in actual throughput.
        now = perf_counter()
        elapsed = now - start
        if elapsed >= 1:
            report = (
                f"{steps / elapsed:.1f} steps/s | {steps * FIXED_DT / elapsed:.2f}x | "
                f"{evaluations / elapsed:.0f} driver evaluations/s"
            )
            if visible:
                report += f" | {frames / elapsed:.1f} FPS"
                pygame.display.set_caption("AI Racing | " + report)
            print(report)
            steps = evaluations = frames = 0
            start = now


def main():
    if TRAINING_MODE == "headless":
        import os
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    try:
        run()
    except KeyboardInterrupt:
        print("Training stopped.")
    finally:
        pygame.quit()


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1 or sys.argv[1:] == ["evolve"]:
        main()
    elif sys.argv[1] == "tune":
        from tuning import main as tune
        tune(sys.argv[2:])
    elif sys.argv[1] == "lab":
        from racing_lab_ui import main as racing_lab
        racing_lab()
    elif sys.argv[1] == "circuit":
        from circuit_lab import main as circuit_lab
        circuit_lab(sys.argv[2:])
    else:
        from ppo_driver import main as run_ppo
        run_ppo()
