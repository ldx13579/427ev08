import gym
from gym import spaces
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
from enum import Enum
import random

from config import Config, WeatherCondition, RoadCondition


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


@dataclass
class TrafficLight:
    phase: int
    phase_timer: int
    position: float


@dataclass
class ConstructionZone:
    start_x: float
    end_x: float
    blocked_lane: int
    speed_limit: float


@dataclass
class EnvContext:
    weather: WeatherCondition
    road_condition: RoadCondition
    friction_coeff: float
    visibility_factor: float
    traffic_density: float
    has_intersection: bool = False
    has_construction: bool = False


class AutonomousDrivingEnv(gym.Env):
    metadata = {'render.modes': ['human']}
    
    def __init__(self, 
                 scenario: str = 'lane_keep',
                 weather: WeatherCondition = WeatherCondition.CLEAR,
                 road_condition: RoadCondition = RoadCondition.NORMAL,
                 context: Optional[EnvContext] = None):
        super().__init__()
        
        self.scenario = scenario
        self.num_lanes = 3
        self.lane_width = Config.LANE_WIDTH
        self.road_length = 2000.0
        
        self.action_space = spaces.Discrete(Config.ACTION_DIM)
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(Config.STATE_DIM,),
            dtype=np.float32
        )
        
        if context is None:
            self.context = EnvContext(
                weather=weather,
                road_condition=road_condition,
                friction_coeff=Config.FRICTION_COEFFICIENT[weather],
                visibility_factor=Config.VISIBILITY_FACTOR[weather],
                traffic_density=1.0
            )
        else:
            self.context = context
        
        self.ego_vehicle: Optional[Vehicle] = None
        self.other_vehicles: List[Vehicle] = []
        self.traffic_lights: List[TrafficLight] = []
        self.construction_zones: List[ConstructionZone] = []
        
        self.current_step = 0
        self.max_steps = Config.MAX_STEPS
        
        self.lane_change_cooldown = 0
        self.lane_change_delay = 10
        
        self.intersection_passed = False
        self.overtake_complete = False
    
    def _get_context_features(self) -> np.ndarray:
        weather_encoding = {
            WeatherCondition.CLEAR: 0.0,
            WeatherCondition.RAINY: 0.5,
            WeatherCondition.SNOWY: 1.0
        }
        
        road_encoding = {
            RoadCondition.NORMAL: 0.0,
            RoadCondition.CONSTRUCTION: 1.0
        }
        
        context_features = np.array([
            weather_encoding[self.context.weather],
            road_encoding[self.context.road_condition],
            self.context.friction_coeff / Config.NORMALIZE_FRICTION_MAX,
            self.context.visibility_factor / Config.NORMALIZE_VISIBILITY_MAX,
            1.0 if self.context.has_intersection else 0.0,
            1.0 if self.context.has_construction else 0.0,
        ], dtype=np.float32)
        
        return context_features
    
    def _get_observation(self) -> np.ndarray:
        if self.ego_vehicle is None:
            base_state = np.zeros(Config.BASE_STATE_DIM, dtype=np.float32)
            context_features = self._get_context_features()
            return np.concatenate([base_state, context_features])
        
        ego_lane_center = self._get_lane_center(self.ego_vehicle.lane)
        lane_offset = self.ego_vehicle.y - ego_lane_center
        
        closest_vehicle_ahead = self._get_closest_vehicle_ahead()
        closest_vehicle_behind = self._get_closest_vehicle_behind()
        
        distance_ahead = closest_vehicle_ahead[0] if closest_vehicle_ahead else 100.0
        speed_diff_ahead = closest_vehicle_ahead[1] if closest_vehicle_ahead else 0.0
        
        distance_behind = closest_vehicle_behind[0] if closest_vehicle_behind else 100.0
        speed_diff_behind = closest_vehicle_behind[1] if closest_vehicle_behind else 0.0
        
        effective_distance_ahead = distance_ahead * self.context.visibility_factor
        effective_distance_behind = distance_behind * self.context.visibility_factor
        
        norm_vx = self.ego_vehicle.vx / Config.NORMALIZE_SPEED_MAX
        norm_vy = self.ego_vehicle.vy / Config.NORMALIZE_SPEED_MAX
        norm_lane_offset = lane_offset / Config.NORMALIZE_LANE_OFFSET_MAX
        norm_lane = self.ego_vehicle.lane / Config.NORMALIZE_LANE_MAX
        norm_distance_ahead = effective_distance_ahead / Config.NORMALIZE_DISTANCE_MAX
        norm_speed_diff_ahead = speed_diff_ahead / Config.NORMALIZE_SPEED_MAX
        norm_distance_behind = effective_distance_behind / Config.NORMALIZE_DISTANCE_MAX
        norm_speed_diff_behind = speed_diff_behind / Config.NORMALIZE_SPEED_MAX
        
        base_state = np.array([
            norm_vx,
            norm_vy,
            norm_lane_offset,
            norm_lane,
            norm_distance_ahead,
            norm_speed_diff_ahead,
            norm_distance_behind,
            norm_speed_diff_behind,
        ], dtype=np.float32)
        
        context_features = self._get_context_features()
        
        state = np.concatenate([base_state, context_features])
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
    
    def _check_traffic_light_violation(self) -> bool:
        if self.ego_vehicle is None:
            return False
        
        for tl in self.traffic_lights:
            if self.ego_vehicle.x > tl.position - 10 and self.ego_vehicle.x < tl.position + 10:
                if tl.phase == Config.INTERSECTION_RED_PHASE:
                    return True
                elif tl.phase == Config.INTERSECTION_YELLOW_PHASE:
                    if self.ego_vehicle.vx > 10:
                        return True
        
        return False
    
    def _check_in_construction_zone(self) -> bool:
        if self.ego_vehicle is None:
            return False
        
        for zone in self.construction_zones:
            if (self.ego_vehicle.x >= zone.start_x and 
                self.ego_vehicle.x <= zone.end_x and
                self.ego_vehicle.lane == zone.blocked_lane):
                return True
        
        return False
    
    def _calculate_collision_risk(self) -> float:
        if self.ego_vehicle is None:
            return 0.0
        
        risk = 0.0
        
        for vehicle in self.other_vehicles:
            dx = vehicle.x - self.ego_vehicle.x
            dy = vehicle.y - self.ego_vehicle.y
            
            longitudinal_risk = 1.0 - min(1.0, abs(dx) / 50.0)
            lateral_risk = 1.0 - min(1.0, abs(dy) / (self.lane_width * 2))
            
            if dx > 0 and vehicle.lane == self.ego_vehicle.lane:
                relative_speed = self.ego_vehicle.vx - vehicle.vx
                if relative_speed > 0:
                    time_to_collision = dx / max(1.0, relative_speed)
                    if time_to_collision < 3.0:
                        risk += (3.0 - time_to_collision) / 3.0
            
            risk += (longitudinal_risk + lateral_risk) * 0.1
        
        risk = min(1.0, risk)
        
        return risk
    
    def _get_construction_zone_info(self) -> Tuple[Optional[float], Optional[float], str]:
        if not self.construction_zones:
            return None, None, 'normal'
        
        for zone in self.construction_zones:
            distance_to_start = zone.start_x - self.ego_vehicle.x
            distance_to_end = zone.end_x - self.ego_vehicle.x
            
            if distance_to_start > 150:
                return None, None, 'normal'
            elif distance_to_start > 100:
                return distance_to_start, zone.speed_limit, 'warning_early'
            elif distance_to_start > 50:
                return distance_to_start, zone.speed_limit, 'warning_mid'
            elif distance_to_start > 0:
                return distance_to_start, zone.speed_limit, 'warning_urgent'
            elif distance_to_end > 0:
                return -distance_to_start, zone.speed_limit, 'in_zone'
        
        return None, None, 'normal'
    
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
        
        distance_to_zone, zone_speed_limit, zone_phase = self._get_construction_zone_info()
        
        base_speed_limit = 30.0
        max_acceleration = 1.0
        
        if zone_phase == 'warning_early':
            speed_ratio = distance_to_zone / 150.0
            base_speed_limit = zone_speed_limit + (30.0 - zone_speed_limit) * speed_ratio
            max_acceleration = 0.6
        elif zone_phase == 'warning_mid':
            speed_ratio = distance_to_zone / 100.0
            base_speed_limit = zone_speed_limit + (30.0 - zone_speed_limit) * speed_ratio * 0.7
            max_acceleration = 0.3
        elif zone_phase == 'warning_urgent':
            speed_ratio = distance_to_zone / 50.0
            base_speed_limit = zone_speed_limit + (30.0 - zone_speed_limit) * speed_ratio * 0.3
            max_acceleration = 0.1
            if acceleration > 0:
                acceleration = 0.0
        elif zone_phase == 'in_zone':
            base_speed_limit = zone_speed_limit
            max_acceleration = 0.2
        
        effective_acceleration = acceleration * self.context.friction_coeff * max_acceleration
        
        self.ego_vehicle.vx += effective_acceleration * 2.0
        
        for zone in self.construction_zones:
            if (self.ego_vehicle.x >= zone.start_x - 20 and 
                self.ego_vehicle.x <= zone.end_x + 20):
                base_speed_limit = min(base_speed_limit, zone.speed_limit)
        
        self.ego_vehicle.vx = np.clip(self.ego_vehicle.vx, 0.0, base_speed_limit)
        
        if lane_change != 0:
            new_lane = self.ego_vehicle.lane + lane_change
            lane_blocked = False
            
            for zone in self.construction_zones:
                if (self.ego_vehicle.x >= zone.start_x - 50 and 
                    self.ego_vehicle.x <= zone.end_x + 50 and
                    new_lane == zone.blocked_lane):
                    lane_blocked = True
                    break
            
            if 0 <= new_lane < self.num_lanes and not lane_blocked:
                self.ego_vehicle.lane = new_lane
                self.ego_vehicle.y = self._get_lane_center(new_lane)
        
        dt = 0.1
        self.ego_vehicle.x += self.ego_vehicle.vx * dt
        self.ego_vehicle.y += self.ego_vehicle.vy * dt
        
        current_lane_center = self._get_lane_center(self.ego_vehicle.lane)
        self.ego_vehicle.y = current_lane_center
    
    def _update_other_vehicles(self):
        dt = 0.1
        min_safe_distance = Config.CAR_LENGTH * 1.5
        
        for vehicle in self.other_vehicles:
            weather_multiplier = Config.WEATHER_FRACTION_MULTIPLIER[self.context.weather]
            vehicle.x += vehicle.vx * weather_multiplier * dt
            
            if vehicle.x < self.ego_vehicle.x - 100 or vehicle.x > self.ego_vehicle.x + 300:
                max_attempts = 10
                found_safe_position = False
                
                for attempt in range(max_attempts):
                    new_x = self.ego_vehicle.x + 150 + np.random.uniform(0, 150)
                    new_lane = np.random.randint(0, self.num_lanes)
                    
                    too_close = False
                    for other_v in self.other_vehicles:
                        if other_v is vehicle:
                            continue
                        if other_v.lane == new_lane:
                            if abs(new_x - other_v.x) < min_safe_distance:
                                too_close = True
                                break
                    
                    if self.ego_vehicle.lane == new_lane:
                        if abs(new_x - self.ego_vehicle.x) < min_safe_distance:
                            too_close = True
                    
                    if not too_close:
                        vehicle.x = new_x
                        vehicle.lane = new_lane
                        vehicle.y = self._get_lane_center(new_lane)
                        vehicle.vx = np.random.uniform(15, 25)
                        found_safe_position = True
                        break
                
                if not found_safe_position:
                    vehicle.x = self.ego_vehicle.x + 200
                    vehicle.lane = np.random.randint(0, self.num_lanes)
                    vehicle.y = self._get_lane_center(vehicle.lane)
                    vehicle.vx = np.random.uniform(15, 25)
    
    def _update_traffic_lights(self):
        for tl in self.traffic_lights:
            tl.phase_timer += 1
            if tl.phase_timer >= Config.INTERSECTION_PHASE_DURATION:
                tl.phase_timer = 0
                tl.phase = (tl.phase + 1) % 3
    
    def _calculate_reward(self) -> Tuple[float, Dict]:
        reward = 0.0
        info = {}
        
        if self.ego_vehicle is None:
            return reward, info
        
        for vehicle in self.other_vehicles:
            if self._check_collision(self.ego_vehicle, vehicle):
                reward += Config.COLLISION_PENALTY
                info['collision'] = True
                info['collision_risk'] = self._calculate_collision_risk()
                return reward, info
        
        if self._check_off_road():
            reward += Config.OFF_ROAD_PENALTY
            info['off_road'] = True
            info['collision_risk'] = 0.0
            return reward, info
        
        if self._check_traffic_light_violation():
            reward += Config.TRAFFIC_LIGHT_VIOLATION_PENALTY
            info['traffic_light_violation'] = True
        else:
            info['traffic_light_violation'] = False
        
        if self._check_in_construction_zone():
            reward += Config.OFF_ROAD_PENALTY * 0.5
            info['in_construction_zone'] = True
        else:
            info['in_construction_zone'] = False
        
        lane_center = self._get_lane_center(self.ego_vehicle.lane)
        lane_deviation = abs(self.ego_vehicle.y - lane_center)
        lane_keeping_score = 1 - lane_deviation / (self.lane_width / 2)
        reward += Config.LANE_KEEP_REWARD * lane_keeping_score
        
        weather_multiplier = Config.WEATHER_FRACTION_MULTIPLIER[self.context.weather]
        reward += Config.SPEED_REWARD * self.ego_vehicle.vx * weather_multiplier
        
        collision_risk = self._calculate_collision_risk()
        info['collision_risk'] = collision_risk
        reward -= collision_risk * Config.COLLISION_RISK_WEIGHT
        
        info['collision'] = False
        info['off_road'] = False
        info['lane_keeping'] = lane_keeping_score
        info['speed'] = self.ego_vehicle.vx
        info['weather'] = self.context.weather.value
        info['friction_coeff'] = self.context.friction_coeff
        info['visibility'] = self.context.visibility_factor
        
        return reward, info
    
    def _check_done(self, info: Dict) -> bool:
        if info.get('collision', False) or info.get('off_road', False):
            return True
        
        if self.current_step >= self.max_steps:
            return True
        
        if self.scenario == 'overtake' and self.overtake_complete:
            return True
        
        if self.scenario == 'intersection' and self.intersection_passed:
            return True
        
        return False
    
    def _parse_scenario_name(self, scenario_name: str) -> Tuple[str, WeatherCondition, RoadCondition]:
        parts = scenario_name.split('_')
        
        base_scenario = parts[0]
        if len(parts) >= 2 and parts[0] in ['lane', 'overtake', 'obstacle']:
            base_scenario = parts[0] + '_' + parts[1]
            weather_str = parts[2] if len(parts) > 2 else 'clear'
        else:
            base_scenario = scenario_name
            weather_str = 'clear'
        
        weather_map = {
            'clear': WeatherCondition.CLEAR,
            'rainy': WeatherCondition.RAINY,
            'snowy': WeatherCondition.SNOWY
        }
        
        road_condition = RoadCondition.NORMAL
        if 'construction' in scenario_name:
            road_condition = RoadCondition.CONSTRUCTION
        
        weather = weather_map.get(weather_str, WeatherCondition.CLEAR)
        
        return base_scenario, weather, road_condition
    
    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.lane_change_cooldown = 0
        self.overtake_complete = False
        self.overtake_rewarded = False
        self.overtake_target_passed = False
        self.original_lane = 1
        self.intersection_passed = False
        self.intersection_rewarded = False
        
        base_scenario, weather, road_condition = self._parse_scenario_name(self.scenario)
        self.scenario = base_scenario
        
        self.context = EnvContext(
            weather=weather,
            road_condition=road_condition,
            friction_coeff=Config.FRICTION_COEFFICIENT[weather],
            visibility_factor=Config.VISIBILITY_FACTOR[weather],
            traffic_density=1.0,
            has_intersection=(base_scenario == 'intersection'),
            has_construction=(road_condition == RoadCondition.CONSTRUCTION)
        )
        
        self.ego_vehicle = Vehicle(
            x=0.0,
            y=self._get_lane_center(1),
            vx=20.0,
            vy=0.0,
            lane=1
        )
        self.original_lane = 1
        
        self.other_vehicles = []
        self.traffic_lights = []
        self.construction_zones = []
        
        if self.scenario == 'lane_keep':
            self._init_lane_keep_scenario()
        elif self.scenario == 'overtake':
            self._init_overtake_scenario()
        elif self.scenario == 'obstacle_avoid':
            self._init_obstacle_avoid_scenario()
        elif self.scenario == 'intersection':
            self._init_intersection_scenario()
        elif self.scenario == 'construction':
            self._init_construction_scenario()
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
            vx=12.0,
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
    
    def _init_intersection_scenario(self):
        traffic_light = TrafficLight(
            phase=Config.INTERSECTION_GREEN_PHASE,
            phase_timer=0,
            position=300.0
        )
        self.traffic_lights.append(traffic_light)
        
        for i in range(6):
            lane = np.random.randint(0, self.num_lanes)
            vehicle = Vehicle(
                x=50 + i * 70,
                y=self._get_lane_center(lane),
                vx=np.random.uniform(12, 20),
                vy=0.0,
                lane=lane
            )
            self.other_vehicles.append(vehicle)
    
    def _init_construction_scenario(self):
        construction_zone = ConstructionZone(
            start_x=200.0,
            end_x=400.0,
            blocked_lane=1,
            speed_limit=Config.CONSTRUCTION_SPEED_LIMIT
        )
        self.construction_zones.append(construction_zone)
        
        for i in range(5):
            lane = np.random.choice([0, 2])
            vehicle = Vehicle(
                x=80 + i * 90,
                y=self._get_lane_center(lane),
                vx=np.random.uniform(10, 18),
                vy=0.0,
                lane=lane
            )
            self.other_vehicles.append(vehicle)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        self.current_step += 1
        
        self._execute_action(action)
        self._update_other_vehicles()
        self._update_traffic_lights()
        
        reward, info = self._calculate_reward()
        done = self._check_done(info)
        
        if self.scenario == 'overtake':
            info['overtake_phase'] = 'in_progress'
            
            for vehicle in self.other_vehicles:
                if vehicle.lane == self.original_lane:
                    if self.ego_vehicle.x > vehicle.x + vehicle.length:
                        self.overtake_target_passed = True
                        info['overtake_phase'] = 'passed_target'
                    
                    if (self.overtake_target_passed and 
                        self.ego_vehicle.lane == self.original_lane and
                        not self.overtake_rewarded):
                        self.overtake_complete = True
                        self.overtake_rewarded = True
                        reward += Config.OVERTAKE_REWARD
                        info['overtake_complete'] = True
                        info['overtake_phase'] = 'complete'
                        break
        
        if self.scenario == 'intersection':
            for tl in self.traffic_lights:
                if self.ego_vehicle.x > tl.position + 5 and not self.intersection_rewarded:
                    self.intersection_passed = True
                    self.intersection_rewarded = True
                    reward += Config.INTERSECTION_PASS_REWARD
                    info['intersection_passed'] = True
                    break
        
        observation = self._get_observation()
        
        return observation, reward, done, info
    
    def render(self, mode: str = 'human'):
        pass
    
    def close(self):
        pass
