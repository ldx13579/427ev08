import torch
from enum import Enum


class WeatherCondition(Enum):
    CLEAR = "clear"
    RAINY = "rainy"
    SNOWY = "snowy"


class RoadCondition(Enum):
    NORMAL = "normal"
    CONSTRUCTION = "construction"


class Config:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    SEED = 42
    
    BASE_STATE_DIM = 8
    ENV_CONTEXT_DIM = 6
    STATE_DIM = BASE_STATE_DIM + ENV_CONTEXT_DIM
    ACTION_DIM = 5
    
    TRAIN_EPISODES = 500
    EVAL_EPISODES = 50
    MAX_STEPS = 500
    
    LEARNING_RATE = 1e-3
    GAMMA = 0.99
    TAU = 0.005
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 0.995
    
    BUFFER_SIZE = 100000
    BATCH_SIZE = 64
    UPDATE_EVERY = 4
    TARGET_UPDATE_EVERY = 10
    
    PER_ALPHA = 0.6
    PER_BETA_START = 0.4
    PER_BETA_FRAMES = 100000
    PER_EPSILON = 1e-6
    
    LANE_WIDTH = 3.7
    CAR_LENGTH = 4.5
    CAR_WIDTH = 2.0
    CAR_HALF_LENGTH = CAR_LENGTH / 2.0
    CAR_HALF_WIDTH = CAR_WIDTH / 2.0
    
    NORMALIZE_SPEED_MAX = 30.0
    NORMALIZE_DISTANCE_MAX = 100.0
    NORMALIZE_LANE_OFFSET_MAX = LANE_WIDTH / 2.0
    NORMALIZE_LANE_MAX = 2.0
    NORMALIZE_FRICTION_MAX = 1.0
    NORMALIZE_VISIBILITY_MAX = 1.0
    
    WEATHER_FRACTION_MULTIPLIER = {
        WeatherCondition.CLEAR: 1.0,
        WeatherCondition.RAINY: 0.7,
        WeatherCondition.SNOWY: 0.4
    }
    
    FRICTION_COEFFICIENT = {
        WeatherCondition.CLEAR: 1.0,
        WeatherCondition.RAINY: 0.6,
        WeatherCondition.SNOWY: 0.3
    }
    
    VISIBILITY_FACTOR = {
        WeatherCondition.CLEAR: 1.0,
        WeatherCondition.RAINY: 0.6,
        WeatherCondition.SNOWY: 0.3
    }
    
    CONSTRUCTION_SPEED_LIMIT = 10.0
    CONSTRUCTION_LANE_BLOCKED_PROB = 0.5
    
    LANE_KEEP_REWARD = 1.0
    COLLISION_PENALTY = -100.0
    OFF_ROAD_PENALTY = -50.0
    SPEED_REWARD = 0.1
    OVERTAKE_REWARD = 10.0
    INTERSECTION_PASS_REWARD = 20.0
    TRAFFIC_LIGHT_VIOLATION_PENALTY = -30.0
    
    RISK_SENSITIVE_COEFFICIENT = 0.5
    RISK_THRESHOLD = 0.1
    COLLISION_RISK_WEIGHT = 2.0
    
    MAML_META_BATCH_SIZE = 4
    MAML_ADAPTATION_STEPS = 5
    MAML_ADAPTATION_LR = 0.01
    MAML_META_LR = 1e-3
    MAML_FAST_BATCH_SIZE = 32
    
    META_TRAIN_SCENARIOS = [
        'lane_keep_clear',
        'lane_keep_rainy',
        'overtake_clear',
        'obstacle_avoid_clear'
    ]
    
    META_TEST_SCENARIOS = [
        'lane_keep_snowy',
        'overtake_rainy',
        'obstacle_avoid_snowy',
        'intersection_clear',
        'construction_rainy'
    ]
    
    INTERSECTION_PHASE_DURATION = 50
    INTERSECTION_GREEN_PHASE = 0
    INTERSECTION_YELLOW_PHASE = 1
    INTERSECTION_RED_PHASE = 2
    
    SAVE_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    RESULTS_DIR = "./results"
