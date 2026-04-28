import gym
from gym import spaces
import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
from config import Config


@dataclass
class Vehicle:
    x: float
    y: float
    vx: float
    vy: float
    lane: int
    length: float = Config.CAR_LENGTH
    width: float = Config.CAR_WIDTH
    half_length: float = Config.CAR_HALF_LENGTH
    half_width: float = Config.CAR_HALF_WIDTH


class AutonomousDrivingEnv(gym.Env):
    metadata = {'render.modes': ['human']}
    
    def __init__(self, scenario: str = 'lane_keep'):
        super().__init__()
        
        self.scenario = scenario
        self.num_lanes = 3
        self.lane_width = Config.LANE_WIDTH
        self.road_length = 1000.0
        
        self.action_space = spaces.Discrete(Config.ACTION_DIM)
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(Config.STATE_DIM,),
            dtype=np.float32
        )
        
        self.ego_vehicle: Optional[Vehicle] = None
        self.other_vehicles: list = []
        self.current_step = 0
        self.max_steps = Config.MAX_STEPS
        
        self.lane_change_cooldown = 0
        self.lane_change_delay = 10
    
    def _get_observation(self) -> np.ndarray:
        if self.ego_vehicle is None:
            return np.zeros(Config.STATE_DIM, dtype=np.float32)
        
        ego_lane_center = self._get_lane_center(self.ego_vehicle.lane)
        lane_offset = self.ego_vehicle.y - ego_lane_center
        
        closest_vehicle_ahead = self._get_closest_vehicle_ahead()
        closest_vehicle_behind = self._get_closest_vehicle_behind()
        
        distance_ahead = closest_vehicle_ahead[0] if closest_vehicle_ahead else 100.0
        speed_diff_ahead = closest_vehicle_ahead[1] if closest_vehicle_ahead else 0.0
        
        distance_behind = closest_vehicle_behind[0] if closest_vehicle_behind else 100.0
        speed_diff_behind = closest_vehicle_behind[1] if closest_vehicle_behind else 0.0
        
        norm_vx = self.ego_vehicle.vx / Config.NORMALIZE_SPEED_MAX
        norm_vy = self.ego_vehicle.vy / Config.NORMALIZE_SPEED_MAX
        norm_lane_offset = lane_offset / Config.NORMALIZE_LANE_OFFSET_MAX
        norm_lane = self.ego_vehicle.lane / Config.NORMALIZE_LANE_MAX
        norm_distance_ahead = distance_ahead / Config.NORMALIZE_DISTANCE_MAX
        norm_speed_diff_ahead = speed_diff_ahead / Config.NORMALIZE_SPEED_MAX
        norm_distance_behind = distance_behind / Config.NORMALIZE_DISTANCE_MAX
        norm_speed_diff_behind = speed_diff_behind / Config.NORMALIZE_SPEED_MAX
        
        state = np.array([
            norm_vx,
            norm_vy,
            norm_lane_offset,
            norm_lane,
            norm_distance_ahead,
            norm_speed_diff_ahead,
            norm_distance_behind,
            norm_speed_diff_behind,
        ], dtype=np.float32)
        
        state = np.clip(state, -1.0, 1.0)
        
        return state
    
    def _get_lane_center(self, lane: int) -> float:
        return (lane - 1) * self.lane_width
    
    def _get_closest_vehicle_ahead(self) -> Optional[Tuple[float, float]]:
        if self.ego_vehicle is None:
            return None
        
        min_distance = float('inf')
        speed_diff = 0.0
        found = False
        
        for vehicle in self.other_vehicles:
            if vehicle.lane == self.ego_vehicle.lane and vehicle.x > self.ego_vehicle.x:
                distance = vehicle.x - self.ego_vehicle.x
                if distance < min_distance:
                    min_distance = distance
                    speed_diff = self.ego_vehicle.vx - vehicle.vx
                    found = True
        
        return (min_distance, speed_diff) if found else None
    
    def _get_closest_vehicle_behind(self) -> Optional[Tuple[float, float]]:
        if self.ego_vehicle is None:
            return None
        
        min_distance = float('inf')
        speed_diff = 0.0
        found = False
        
        for vehicle in self.other_vehicles:
            if vehicle.lane == self.ego_vehicle.lane and vehicle.x < self.ego_vehicle.x:
                distance = self.ego_vehicle.x - vehicle.x
                if distance < min_distance:
                    min_distance = distance
                    speed_diff = vehicle.vx - self.ego_vehicle.vx
                    found = True
        
        return (min_distance, speed_diff) if found else None
    
    def _check_collision(self, vehicle1: Vehicle, vehicle2: Vehicle) -> bool:
        longitudinal_overlap = (abs(vehicle1.x - vehicle2.x) < 
                                vehicle1.half_length + vehicle2.half_length)
        lateral_overlap = (abs(vehicle1.y - vehicle2.y) < 
                          vehicle1.half_width + vehicle2.half_width)
        return longitudinal_overlap and lateral_overlap
    
    def _check_off_road(self) -> bool:
        if self.ego_vehicle is None:
            return False
        
        left_bound = -self.lane_width - self.lane_width / 2
        right_bound = (self.num_lanes - 1) * self.lane_width + self.lane_width / 2
        
        return (self.ego_vehicle.y < left_bound or 
                self.ego_vehicle.y > right_bound)
    
    def _execute_action(self, action: int):
        if self.ego_vehicle is None:
            return
        
        if self.lane_change_cooldown > 0:
            self.lane_change_cooldown -= 1
        
        acceleration = 0.0
        lane_change = 0
        
        if action == 0:
            acceleration = 1.0
        elif action == 1:
            acceleration = -1.0
        elif action == 2:
            pass
        elif action == 3:
            if self.lane_change_cooldown == 0:
                lane_change = 1
                self.lane_change_cooldown = self.lane_change_delay
        elif action == 4:
            if self.lane_change_cooldown == 0:
                lane_change = -1
                self.lane_change_cooldown = self.lane_change_delay
        
        self.ego_vehicle.vx += acceleration * 2.0
        self.ego_vehicle.vx = np.clip(self.ego_vehicle.vx, 0.0, 30.0)
        
        if lane_change != 0:
            new_lane = self.ego_vehicle.lane + lane_change
            if 0 <= new_lane < self.num_lanes:
                self.ego_vehicle.lane = new_lane
                self.ego_vehicle.y = self._get_lane_center(new_lane)
        
        dt = 0.1
        self.ego_vehicle.x += self.ego_vehicle.vx * dt
        self.ego_vehicle.y += self.ego_vehicle.vy * dt
        
        current_lane_center = self._get_lane_center(self.ego_vehicle.lane)
        self.ego_vehicle.y = current_lane_center
    
    def _update_other_vehicles(self):
        dt = 0.1
        for vehicle in self.other_vehicles:
            vehicle.x += vehicle.vx * dt
            
            if vehicle.x < self.ego_vehicle.x - 50 or vehicle.x > self.ego_vehicle.x + 200:
                vehicle.x = self.ego_vehicle.x + 100 + np.random.uniform(0, 100)
                vehicle.vx = np.random.uniform(15, 25)
    
    def _calculate_reward(self) -> Tuple[float, Dict]:
        reward = 0.0
        info = {}
        
        if self.ego_vehicle is None:
            return reward, info
        
        for vehicle in self.other_vehicles:
            if self._check_collision(self.ego_vehicle, vehicle):
                reward += Config.COLLISION_PENALTY
                info['collision'] = True
                return reward, info
        
        if self._check_off_road():
            reward += Config.OFF_ROAD_PENALTY
            info['off_road'] = True
            return reward, info
        
        lane_center = self._get_lane_center(self.ego_vehicle.lane)
        lane_deviation = abs(self.ego_vehicle.y - lane_center)
        reward += Config.LANE_KEEP_REWARD * (1 - lane_deviation / (self.lane_width / 2))
        
        reward += Config.SPEED_REWARD * self.ego_vehicle.vx
        
        info['collision'] = False
        info['off_road'] = False
        info['lane_keeping'] = 1 - lane_deviation / (self.lane_width / 2)
        info['speed'] = self.ego_vehicle.vx
        
        return reward, info
    
    def _check_done(self, info: Dict) -> bool:
        if info.get('collision', False) or info.get('off_road', False):
            return True
        
        if self.current_step >= self.max_steps:
            return True
        
        if self.scenario == 'overtake':
            if hasattr(self, 'overtake_complete') and self.overtake_complete:
                return True
        
        return False
    
    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.lane_change_cooldown = 0
        self.overtake_complete = False
        
        self.ego_vehicle = Vehicle(
            x=0.0,
            y=self._get_lane_center(1),
            vx=20.0,
            vy=0.0,
            lane=1
        )
        
        self.other_vehicles = []
        
        if self.scenario == 'lane_keep':
            self._init_lane_keep_scenario()
        elif self.scenario == 'overtake':
            self._init_overtake_scenario()
        elif self.scenario == 'obstacle_avoid':
            self._init_obstacle_avoid_scenario()
        else:
            self._init_lane_keep_scenario()
        
        return self._get_observation()
    
    def _init_lane_keep_scenario(self):
        for i in range(5):
            lane = np.random.randint(0, self.num_lanes)
            vehicle = Vehicle(
                x=50 + i * 60,
                y=self._get_lane_center(lane),
                vx=np.random.uniform(15, 25),
                vy=0.0,
                lane=lane
            )
            self.other_vehicles.append(vehicle)
    
    def _init_overtake_scenario(self):
        target_vehicle = Vehicle(
            x=100.0,
            y=self._get_lane_center(1),
            vx=15.0,
            vy=0.0,
            lane=1
        )
        self.other_vehicles.append(target_vehicle)
        
        for i in range(3):
            lane = np.random.choice([0, 2])
            vehicle = Vehicle(
                x=80 + i * 100,
                y=self._get_lane_center(lane),
                vx=np.random.uniform(18, 22),
                vy=0.0,
                lane=lane
            )
            self.other_vehicles.append(vehicle)
    
    def _init_obstacle_avoid_scenario(self):
        obstacle = Vehicle(
            x=150.0,
            y=self._get_lane_center(1),
            vx=5.0,
            vy=0.0,
            lane=1
        )
        self.other_vehicles.append(obstacle)
        
        for i in range(4):
            lane = np.random.choice([0, 2])
            vehicle = Vehicle(
                x=100 + i * 80,
                y=self._get_lane_center(lane),
                vx=np.random.uniform(18, 25),
                vy=0.0,
                lane=lane
            )
            self.other_vehicles.append(vehicle)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        self.current_step += 1
        
        self._execute_action(action)
        self._update_other_vehicles()
        
        reward, info = self._calculate_reward()
        done = self._check_done(info)
        
        if self.scenario == 'overtake':
            for vehicle in self.other_vehicles:
                if (vehicle.lane == 1 and 
                    self.ego_vehicle.x > vehicle.x + vehicle.length and
                    self.ego_vehicle.lane == 1):
                    self.overtake_complete = True
                    reward += Config.OVERTAKE_REWARD
                    info['overtake_complete'] = True
        
        observation = self._get_observation()
        
        return observation, reward, done, info
    
    def render(self, mode: str = 'human'):
        pass
    
    def close(self):
        pass
