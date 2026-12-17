"""Shared configuration constants for the AI racing simulation."""

import math

from tracks import oval,figure_eight

# Display settings
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
FPS = 60

# Simulation settings
FIXED_DT = 1 / 60
POPULATION_SIZE = 500
GENERATION_DURATION = 20
MAX_STEPS = round(GENERATION_DURATION / FIXED_DT)
RESUME_TRAINING = True

# Vehicle settings
CAR_WIDTH = 40
CAR_HEIGHT = 20
MAX_SPEED = 600
ACCELERATION = 300
BRAKE_POWER = 500
FRICTION = 75
WHEELBASE = 30
MAX_STEERING_ANGLE = 15
MAX_LATERAL_ACCELERATION = 1300
CAR_RADIUS = math.hypot(CAR_WIDTH / 2, CAR_HEIGHT / 2)
SENSOR_LENGTH = 600
SENSOR_ANGLES = [180, 150, 120, 90, 60, 30, 0, -30, -60, -90, -120, -150]

# Neural network and evolution settings
NETWORK_SHAPE = [len(SENSOR_ANGLES) + 1, 12, 8, 2]
WEIGHT_INIT_MIN = -1
WEIGHT_INIT_MAX = 1
ELITE_COUNT = 10
PARENT_COUNT = 10
NEWCOMER_COUNT = 5
MUTATION_RATE = 0.10
MUTATION_STRENGTH = 0.15

# Driver colors
ELITE_COLOR = (255, 215, 0)
OFFSPRING_COLOR = (190, 70, 255)
NEWCOMER_COLOR = (70, 150, 255)

# Track selection
ACTIVE_TRACK = figure_eight

# Track colors
GRASS = (45, 105, 55)
ASPHALT = (65, 65, 70)
BOUNDARY = (235, 235, 235)
FINISH_LINE = (255, 255, 255)

# Debugging
DEBUG = False

TRAINING_MODE = "accelerated"

# Available modes:
# "interactive"
# "accelerated"
# "headless"

TRAINING_RENDER_FPS = 15

# Fixed time step

# PPO rewards are calculated based on this
PROGRESS_REWARD = 10.0
CHECKPOINT_REWARD = 10.0
LAP_REWARD = 100.0
TIME_PENALTY = 1.0
COLLISION_PENALTY = 5.0
