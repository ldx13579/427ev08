import torch
from enum import Enum


class WeatherCondition(Enum):
    CLEAR = "clear"
    RAINY = "rainy"
    SNOWY = "snowy"


class RoadCondition(Enum):
    NORMAL = "normal"
    CONSTRUCTION = "construction"


class HighLevelAction(Enum):
    LANE_KEEP = "lane_keep"
    CHANGE_LEFT = "change_left"
    CHANGE_RIGHT = "change_right"
    PREPARE_OVERTAKE = "prepare_overtake"
    OVERTAKE = "overtake"


class Config:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    SEED = 42
    
    BASE_STATE_DIM = 8
    ENV_CONTEXT_DIM = 6
    STATE_DIM = BASE_STATE_DIM + ENV_CONTEXT_DIM
    
    DISCRETE_ACTION_DIM = 5
    CONTINUOUS_ACTION_DIM = 2
    
    HIGH_LEVEL_STATE_DIM = STATE_DIM
    HIGH_LEVEL_ACTION_DIM = 5
    
    LOW_LEVEL_STATE_DIM = STATE_DIM + 3
    LOW_LEVEL_ACTION_DIM = 2
    
    ACTION_DIM = DISCRETE_ACTION_DIM
    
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
    
    STEERING_MAX = 0.5
    STEERING_MIN = -0.5
    ACCELERATION_MAX = 2.0
    ACCELERATION_MIN = -3.0
    
    DT = 0.1
    
    TARGET_DECISION_DISTANCE = 50.0
    MIN_DECISION_STEPS = 10
    MAX_DECISION_STEPS = 100
    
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
    GOAL_TRACKING_REWARD = 2.0
    SMOOTH_CONTROL_PENALTY = -0.1
    
    HIGH_LEVEL_GOAL_COMPLETION_REWARD = 5.0
    HIGH_LEVEL_LANE_CHANGE_REWARD = 3.0
    HIGH_LEVEL_OVERTAKE_REWARD = 15.0
    HIGH_LEVEL_FAILED_PENALTY = -10.0
    HIGH_LEVEL_SMOOTHNESS_PENALTY = -0.5
    
    RISK_SENSITIVE_COEFFICIENT = 0.5
    RISK_THRESHOLD = 0.1
    COLLISION_RISK_WEIGHT = 2.0
    
    MAML_META_BATCH_SIZE = 4
    MAML_ADAPTATION_STEPS = 5
    MAML_ADAPTATION_LR = 0.01
    MAML_META_LR = 1e-3
    MAML_FAST_BATCH_SIZE = 32
    
    HIERARCHICAL_INNER_LOOP_STEPS = 3
    HIERARCHICAL_OUTER_LOOP_STEPS = 50
    HIERARCHICAL_META_LR = 1e-3
    HIERARCHICAL_ADAPTATION_LR = 0.005
    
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
    
    HIGH_LEVEL_DECISION_INTERVAL = 50
    HIGH_LEVEL_STEPS_PER_DECISION = 50
    
    DDPG_ACTOR_LR = 1e-4
    DDPG_CRITIC_LR = 1e-3
    DDPG_TAU = 0.001
    DDPG_GAMMA = 0.99
    DDPG_BUFFER_SIZE = 100000
    DDPG_BATCH_SIZE = 128
    DDPG_UPDATE_EVERY = 1
    DDPG_POLICY_DELAY = 2
    DDPG_TARGET_NOISE = 0.2
    DDPG_NOISE_CLIP = 0.5
    DDPG_EXPLORATION_NOISE = 0.1
    
    ATTENTION_NUM_HEADS = 4
    ATTENTION_HIDDEN_DIM = 64
    ATTENTION_VISUALIZATION_DIM = 128
    ATTENTION_REGULARIZATION_WEIGHT = 0.01
    ATTENTION_ENTROPY_WEIGHT = 0.001
    
    SAVE_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    RESULTS_DIR = "./results"
    VISUALIZATION_DIR = "./visualizations"
