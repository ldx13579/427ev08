import torch

class Config:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    SEED = 42
    
    STATE_DIM = 8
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
    
    LANE_KEEP_REWARD = 1.0
    COLLISION_PENALTY = -100.0
    OFF_ROAD_PENALTY = -50.0
    SPEED_REWARD = 0.1
    OVERTAKE_REWARD = 10.0
    
    SAVE_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    RESULTS_DIR = "./results"
