import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
import os

from config import Config


@dataclass
class AttentionOutput:
    attention_weights: np.ndarray
    heatmap: np.ndarray
    key_objects: List[Dict]
    interpretation: str


class MultiHeadAttentionInterpreter(nn.Module):
    def __init__(self,
                 state_dim: int = Config.HIGH_LEVEL_STATE_DIM,
                 num_heads: int = Config.ATTENTION_NUM_HEADS,
                 hidden_dim: int = Config.ATTENTION_HIDDEN_DIM,
                 visualization_dim: int = Config.ATTENTION_VISUALIZATION_DIM):
        super().__init__()
        
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0, "Hidden dim must be divisible by num_heads"
        
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        
        self.state_factor_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )
        
        self.heatmap_projector = nn.Sequential(
            nn.Linear(num_heads, visualization_dim // 2),
            nn.ReLU(),
            nn.Linear(visualization_dim // 2, visualization_dim),
            nn.Sigmoid()
        )
        
        self.decision_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, Config.HIGH_LEVEL_ACTION_DIM)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return x.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
    
    def _scaled_dot_product_attention(self,
                                      q: torch.Tensor,
                                      k: torch.Tensor,
                                      v: torch.Tensor,
                                      mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        d_k = q.size(-1)
        
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        output = torch.matmul(attn_weights, v)
        
        return output, attn_weights
    
    def forward(self,
                state: torch.Tensor,
                return_attention: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        
        batch_size = state.shape[0]
        
        state_encoded = self.state_encoder(state)
        state_factors = self.state_factor_encoder(state)
        
        q = self._split_heads(self.W_q(state_encoded))
        k = self._split_heads(self.W_k(state_encoded))
        v = self._split_heads(self.W_v(state_encoded))
        
        attn_output, attn_weights = self._scaled_dot_product_attention(q, k, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_dim)
        attn_output = self.W_o(attn_output).squeeze(1)
        
        decision_logits = self.decision_classifier(attn_output)
        
        if return_attention:
            return decision_logits, attn_weights, state_factors
        else:
            return decision_logits, None, state_factors


class DecisionInterpreter:
    def __init__(self,
                 attention_model: Optional[MultiHeadAttentionInterpreter] = None,
                 lane_width: float = Config.LANE_WIDTH):
        
        self.attention_model = attention_model if attention_model is not None else MultiHeadAttentionInterpreter()
        self.attention_model = self.attention_model.to(Config.DEVICE)
        self.lane_width = lane_width
        
        self.state_feature_names = [
            'normalized_vx',
            'normalized_vy',
            'normalized_lane_offset',
            'normalized_lane',
            'normalized_distance_ahead',
            'normalized_speed_diff_ahead',
            'normalized_distance_behind',
            'normalized_speed_diff_behind',
            'weather_encoding',
            'road_encoding',
            'friction_coeff',
            'visibility_factor',
            'has_intersection',
            'has_construction'
        ]
        
        self.high_level_action_names = [
            'LANE_KEEP',
            'CHANGE_LEFT',
            'CHANGE_RIGHT',
            'PREPARE_OVERTAKE',
            'OVERTAKE'
        ]
    
    def interpret(self,
                  state: np.ndarray,
                  predicted_action: Optional[int] = None,
                  ego_position: Optional[Tuple[float, float]] = None,
                  other_vehicles: Optional[List] = None,
                  lane_info: Optional[Dict] = None) -> AttentionOutput:
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            decision_logits, attn_weights, state_factors = self.attention_model(state_tensor)
            
            if predicted_action is None:
                predicted_action = torch.argmax(decision_logits, dim=1).item()
            
            attn_weights_np = attn_weights.cpu().numpy()[0]
            state_factors_np = state_factors.cpu().numpy()[0]
        
        per_head_attention = np.mean(attn_weights_np, axis=1)
        avg_attention = np.mean(per_head_attention, axis=0)
        
        feature_importance = self._calculate_feature_importance(avg_attention, state)
        
        heatmap = self._generate_heatmap(
            attn_weights_np,
            state,
            ego_position,
            other_vehicles,
            lane_info
        )
        
        key_objects = self._identify_key_objects(
            feature_importance,
            state,
            other_vehicles,
            lane_info
        )
        
        interpretation = self._generate_interpretation(
            predicted_action,
            feature_importance,
            key_objects
        )
        
        return AttentionOutput(
            attention_weights=avg_attention,
            heatmap=heatmap,
            key_objects=key_objects,
            interpretation=interpretation
        )
    
    def _calculate_feature_importance(self,
                                        avg_attention: np.ndarray,
                                        state: np.ndarray) -> Dict[str, float]:
        
        importance = {}
        
        for i, name in enumerate(self.state_feature_names):
            if i < len(avg_attention):
                importance[name] = float(avg_attention[i % len(avg_attention)])
        
        return importance
    
    def _generate_heatmap(self,
                          attn_weights: np.ndarray,
                          state: np.ndarray,
                          ego_position: Optional[Tuple[float, float]] = None,
                          other_vehicles: Optional[List] = None,
                          lane_info: Optional[Dict] = None) -> np.ndarray:
        
        num_heads = attn_weights.shape[0]
        
        head_attention = np.mean(attn_weights, axis=1)
        
        attn_tensor = torch.FloatTensor(head_attention).unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            heatmap_flat = self.attention_model.heatmap_projector(attn_tensor)
            heatmap_flat = heatmap_flat.cpu().numpy()[0]
        
        heatmap_size = int(np.sqrt(len(heatmap_flat)))
        if heatmap_size * heatmap_size != len(heatmap_flat):
            heatmap_size = 11
            heatmap = np.zeros((heatmap_size, heatmap_size))
            heatmap_flat = heatmap_flat[:heatmap_size * heatmap_size]
        
        heatmap = heatmap_flat.reshape(heatmap_size, heatmap_size)
        
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap
    
    def _identify_key_objects(self,
                              feature_importance: Dict[str, float],
                              state: np.ndarray,
                              other_vehicles: Optional[List] = None,
                              lane_info: Optional[Dict] = None) -> List[Dict]:
        
        key_objects = []
        
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        for feature_name, importance in sorted_features[:5]:
            if 'distance_ahead' in feature_name and importance > 0.1:
                if other_vehicles and len(other_vehicles) > 0:
                    key_objects.append({
                        'type': 'vehicle_ahead',
                        'importance': importance,
                        'description': '前方车辆 - 高注意力'
                    })
            
            if 'lane_offset' in feature_name and importance > 0.1:
                key_objects.append({
                    'type': 'lane_line',
                    'importance': importance,
                    'description': '车道线 - 影响车道保持决策'
                })
            
            if 'speed' in feature_name and importance > 0.05:
                key_objects.append({
                    'type': 'ego_speed',
                    'importance': importance,
                    'description': '自车速度 - 影响加速/减速决策'
                })
            
            if 'intersection' in feature_name and importance > 0.1:
                key_objects.append({
                    'type': 'intersection',
                    'importance': importance,
                    'description': '交叉路口 - 影响通行决策'
                })
            
            if 'construction' in feature_name and importance > 0.1:
                key_objects.append({
                    'type': 'construction_zone',
                    'importance': importance,
                    'description': '施工区 - 需要减速避让'
                })
            
            if 'weather' in feature_name or 'visibility' in feature_name:
                if importance > 0.08:
                    key_objects.append({
                        'type': 'environmental_condition',
                        'importance': importance,
                        'description': '天气/能见度 - 影响摩擦和视野'
                    })
        
        return key_objects
    
    def _generate_interpretation(self,
                                   action: int,
                                   feature_importance: Dict[str, float],
                                   key_objects: List[Dict]) -> str:
        
        action_name = self.high_level_action_names[action]
        
        interpretation_parts = [
            f"决策结果: {action_name}",
            "",
            "决策依据分析:"
        ]
        
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
        
        for feature_name, importance in top_features:
            feature_desc = self._get_feature_description(feature_name)
            interpretation_parts.append(f"  - {feature_desc}: 注意力权重 {importance:.3f}")
        
        interpretation_parts.append("")
        interpretation_parts.append("关键影响对象:")
        
        for obj in key_objects:
            interpretation_parts.append(f"  - [{obj['type']}] {obj['description']} (重要性: {obj['importance']:.3f})")
        
        interpretation_parts.append("")
        interpretation_parts.append(self._generate_action_specific_explanation(action, key_objects))
        
        return "\n".join(interpretation_parts)
    
    def _get_feature_description(self, feature_name: str) -> str:
        descriptions = {
            'normalized_vx': '纵向速度',
            'normalized_vy': '横向速度',
            'normalized_lane_offset': '车道偏移量',
            'normalized_lane': '当前车道',
            'normalized_distance_ahead': '前方距离',
            'normalized_speed_diff_ahead': '前车速度差',
            'normalized_distance_behind': '后方距离',
            'normalized_speed_diff_behind': '后车速度差',
            'weather_encoding': '天气状况',
            'road_encoding': '道路状况',
            'friction_coeff': '摩擦系数',
            'visibility_factor': '能见度',
            'has_intersection': '交叉路口',
            'has_construction': '施工区'
        }
        return descriptions.get(feature_name, feature_name)
    
    def _generate_action_specific_explanation(self,
                                                action: int,
                                                key_objects: List[Dict]) -> str:
        action_name = self.high_level_action_names[action]
        
        explanations = {
            'LANE_KEEP': """
车道保持决策分析:
  - 基于当前车道位置和偏移量
  - 前后方车辆距离均在安全范围内
  - 建议: 保持当前车速和车道行驶
""",
            'CHANGE_LEFT': """
向左变道决策分析:
  - 左车道被判定为安全可行
  - 可能原因: 前车过慢、需要超车、左车道更通畅
  - 建议: 检查左后视镜和盲区后执行变道
""",
            'CHANGE_RIGHT': """
向右变道决策分析:
  - 右车道被判定为安全可行
  - 可能原因: 需要让行、出口准备、右车道更通畅
  - 建议: 检查右后视镜和盲区后执行变道
""",
            'PREPARE_OVERTAKE': """
超车准备决策分析:
  - 检测到前方有慢车且安全距离充足
  - 左车道空闲或有足够空间
  - 建议: 加速接近前车并准备变道超车
""",
            'OVERTAKE': """
超车执行决策分析:
  - 已确认安全变道条件
  - 超越后将切回原车道
  - 建议: 执行超车并注意后方车辆
"""
        }
        
        return explanations.get(action_name, f"未知动作: {action_name}")
    
    def save_attention_model(self, path: str):
        torch.save(self.attention_model.state_dict(), path)
        print(f"Attention model saved to {path}")
    
    def load_attention_model(self, path: str):
        self.attention_model.load_state_dict(torch.load(path, map_location=Config.DEVICE))
        print(f"Attention model loaded from {path}")
    
    def generate_visualization_data(self,
                                      attention_output: AttentionOutput,
                                      ego_position: Tuple[float, float],
                                      other_vehicles: Optional[List] = None,
                                      save_path: Optional[str] = None) -> Dict:
        
        visualization_data = {
            'heatmap': attention_output.heatmap.tolist(),
            'attention_weights': attention_output.attention_weights.tolist(),
            'key_objects': attention_output.key_objects,
            'interpretation': attention_output.interpretation,
            'ego_position': ego_position,
            'other_vehicles': [
                {'x': v.x, 'y': v.y, 'vx': v.vx, 'lane': v.lane}
                for v in (other_vehicles if other_vehicles else [])
            ]
        }
        
        if save_path:
            import json
            with open(save_path, 'w') as f:
                json.dump(visualization_data, f, indent=2)
        
        return visualization_data
