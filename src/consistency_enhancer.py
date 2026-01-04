"""
一致性增强模块
使用光流和时间窗口增强视频帧间的一致性
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple
from collections import deque
from loguru import logger


class ConsistencyEnhancer:
    """视频一致性增强器"""
    
    def __init__(self, 
                 flow_weight: float = 0.3,
                 temporal_window: int = 3,
                 blend_mode: str = 'weighted'):
        """
        初始化一致性增强器
        
        Args:
            flow_weight: 光流权重 (0-1)，控制前一帧对当前帧的影响
            temporal_window: 时间窗口大小，用于多帧平滑
            blend_mode: 混合模式 ('weighted', 'average', 'median')
        """
        self.flow_weight = flow_weight
        self.temporal_window = temporal_window
        self.blend_mode = blend_mode
        
        # 帧缓冲区
        self.frame_buffer = deque(maxlen=temporal_window)
        
        logger.info(f"一致性增强器初始化: flow_weight={flow_weight}, "
                   f"temporal_window={temporal_window}, blend_mode={blend_mode}")
    
    def reset(self):
        """重置缓冲区"""
        self.frame_buffer.clear()
    
    def enhance_with_flow(self, 
                         current_frame: np.ndarray,
                         previous_frame: Optional[np.ndarray],
                         flow: Optional[np.ndarray]) -> np.ndarray:
        """
        使用光流增强当前帧
        
        Args:
            current_frame: 当前帧
            previous_frame: 前一帧
            flow: 光流
            
        Returns:
            增强后的帧
        """
        # 如果没有前一帧或光流，直接返回当前帧
        if previous_frame is None or flow is None or self.flow_weight == 0:
            return current_frame
        
        # 使用光流扭曲前一帧
        h, w = current_frame.shape[:2]
        flow_map = np.zeros((h, w, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(w)
        flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
        flow_map += flow
        
        warped_prev = cv2.remap(
            previous_frame,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        # 混合当前帧和扭曲的前一帧
        enhanced = cv2.addWeighted(
            current_frame, 1 - self.flow_weight,
            warped_prev, self.flow_weight,
            0
        )
        
        return enhanced
    
    def enhance_with_temporal_window(self, frame: np.ndarray) -> np.ndarray:
        """
        使用时间窗口增强帧
        
        Args:
            frame: 输入帧
            
        Returns:
            增强后的帧
        """
        # 添加到缓冲区
        self.frame_buffer.append(frame.copy())
        
        # 如果缓冲区未满，直接返回当前帧
        if len(self.frame_buffer) < self.temporal_window:
            return frame
        
        # 根据混合模式处理
        if self.blend_mode == 'average':
            # 简单平均
            enhanced = np.mean(list(self.frame_buffer), axis=0).astype(np.uint8)
        
        elif self.blend_mode == 'weighted':
            # 加权平均（越近的帧权重越大）
            weights = np.linspace(0.5, 1.0, len(self.frame_buffer))
            weights = weights / weights.sum()
            
            enhanced = np.zeros_like(frame, dtype=np.float32)
            for i, f in enumerate(self.frame_buffer):
                enhanced += f.astype(np.float32) * weights[i]
            enhanced = enhanced.astype(np.uint8)
        
        elif self.blend_mode == 'median':
            # 中值滤波
            enhanced = np.median(list(self.frame_buffer), axis=0).astype(np.uint8)
        
        else:
            enhanced = frame
        
        return enhanced
    
    def enhance_frame(self,
                     current_frame: np.ndarray,
                     previous_frame: Optional[np.ndarray] = None,
                     flow: Optional[np.ndarray] = None,
                     use_temporal: bool = True) -> np.ndarray:
        """
        综合增强帧
        
        Args:
            current_frame: 当前帧
            previous_frame: 前一帧
            flow: 光流
            use_temporal: 是否使用时间窗口
            
        Returns:
            增强后的帧
        """
        # 首先使用光流增强
        enhanced = self.enhance_with_flow(current_frame, previous_frame, flow)
        
        # 然后使用时间窗口平滑
        if use_temporal and self.temporal_window > 1:
            enhanced = self.enhance_with_temporal_window(enhanced)
        
        return enhanced


class AdaptiveConsistencyEnhancer(ConsistencyEnhancer):
    """自适应一致性增强器"""
    
    def __init__(self,
                 flow_weight: float = 0.3,
                 temporal_window: int = 3,
                 blend_mode: str = 'weighted',
                 motion_threshold: float = 10.0):
        """
        初始化自适应一致性增强器
        
        Args:
            flow_weight: 基础光流权重
            temporal_window: 时间窗口大小
            blend_mode: 混合模式
            motion_threshold: 运动阈值，用于自适应调整权重
        """
        super().__init__(flow_weight, temporal_window, blend_mode)
        self.motion_threshold = motion_threshold
        
        logger.info(f"自适应一致性增强器初始化: motion_threshold={motion_threshold}")
    
    def calculate_motion_magnitude(self, flow: np.ndarray) -> float:
        """
        计算光流的运动幅度
        
        Args:
            flow: 光流
            
        Returns:
            平均运动幅度
        """
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        return np.mean(magnitude)
    
    def adaptive_flow_weight(self, flow: np.ndarray) -> float:
        """
        根据运动幅度自适应调整光流权重
        
        Args:
            flow: 光流
            
        Returns:
            调整后的权重
        """
        motion = self.calculate_motion_magnitude(flow)
        
        # 运动越大，权重越小（避免运动模糊）
        if motion > self.motion_threshold:
            weight = self.flow_weight * (self.motion_threshold / motion)
        else:
            weight = self.flow_weight
        
        return np.clip(weight, 0, 1)
    
    def enhance_with_flow(self,
                         current_frame: np.ndarray,
                         previous_frame: Optional[np.ndarray],
                         flow: Optional[np.ndarray]) -> np.ndarray:
        """
        使用自适应光流增强当前帧
        
        Args:
            current_frame: 当前帧
            previous_frame: 前一帧
            flow: 光流
            
        Returns:
            增强后的帧
        """
        if previous_frame is None or flow is None:
            return current_frame
        
        # 自适应调整权重
        adaptive_weight = self.adaptive_flow_weight(flow)
        
        # 使用光流扭曲前一帧
        h, w = current_frame.shape[:2]
        flow_map = np.zeros((h, w, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(w)
        flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
        flow_map += flow
        
        warped_prev = cv2.remap(
            previous_frame,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        # 混合
        enhanced = cv2.addWeighted(
            current_frame, 1 - adaptive_weight,
            warped_prev, adaptive_weight,
            0
        )
        
        return enhanced


class OcclusionAwareEnhancer(ConsistencyEnhancer):
    """遮挡感知的一致性增强器"""
    
    def __init__(self,
                 flow_weight: float = 0.3,
                 temporal_window: int = 3,
                 blend_mode: str = 'weighted',
                 occlusion_threshold: float = 0.5):
        """
        初始化遮挡感知增强器
        
        Args:
            flow_weight: 光流权重
            temporal_window: 时间窗口大小
            blend_mode: 混合模式
            occlusion_threshold: 遮挡阈值
        """
        super().__init__(flow_weight, temporal_window, blend_mode)
        self.occlusion_threshold = occlusion_threshold
        
        logger.info(f"遮挡感知增强器初始化: occlusion_threshold={occlusion_threshold}")
    
    def detect_occlusion(self,
                        current_frame: np.ndarray,
                        warped_prev: np.ndarray) -> np.ndarray:
        """
        检测遮挡区域
        
        Args:
            current_frame: 当前帧
            warped_prev: 扭曲的前一帧
            
        Returns:
            遮挡掩码 (0-1)
        """
        # 计算帧差
        diff = np.abs(current_frame.astype(float) - warped_prev.astype(float))
        diff = np.mean(diff, axis=2)
        
        # 归一化
        diff = diff / 255.0
        
        # 生成遮挡掩码
        occlusion_mask = (diff > self.occlusion_threshold).astype(float)
        
        # 平滑掩码
        occlusion_mask = cv2.GaussianBlur(occlusion_mask, (5, 5), 0)
        
        return occlusion_mask
    
    def enhance_with_flow(self,
                         current_frame: np.ndarray,
                         previous_frame: Optional[np.ndarray],
                         flow: Optional[np.ndarray]) -> np.ndarray:
        """
        使用遮挡感知增强当前帧
        
        Args:
            current_frame: 当前帧
            previous_frame: 前一帧
            flow: 光流
            
        Returns:
            增强后的帧
        """
        if previous_frame is None or flow is None or self.flow_weight == 0:
            return current_frame
        
        # 扭曲前一帧
        h, w = current_frame.shape[:2]
        flow_map = np.zeros((h, w, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(w)
        flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
        flow_map += flow
        
        warped_prev = cv2.remap(
            previous_frame,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        # 检测遮挡
        occlusion_mask = self.detect_occlusion(current_frame, warped_prev)
        
        # 在非遮挡区域使用光流增强
        weight_map = self.flow_weight * (1 - occlusion_mask)
        weight_map = np.expand_dims(weight_map, axis=2)
        
        enhanced = (current_frame.astype(float) * (1 - weight_map) +
                   warped_prev.astype(float) * weight_map)
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced


def create_consistency_enhancer(enhancer_type: str = 'basic',
                               flow_weight: float = 0.3,
                               temporal_window: int = 3,
                               **kwargs) -> ConsistencyEnhancer:
    """
    创建一致性增强器的工厂函数
    
    Args:
        enhancer_type: 增强器类型 ('basic', 'adaptive', 'occlusion_aware')
        flow_weight: 光流权重
        temporal_window: 时间窗口大小
        **kwargs: 其他参数
        
    Returns:
        一致性增强器
    """
    if enhancer_type == 'basic':
        return ConsistencyEnhancer(flow_weight, temporal_window, **kwargs)
    elif enhancer_type == 'adaptive':
        return AdaptiveConsistencyEnhancer(flow_weight, temporal_window, **kwargs)
    elif enhancer_type == 'occlusion_aware':
        return OcclusionAwareEnhancer(flow_weight, temporal_window, **kwargs)
    else:
        logger.warning(f"未知的增强器类型: {enhancer_type}，使用基础增强器")
        return ConsistencyEnhancer(flow_weight, temporal_window, **kwargs)


if __name__ == "__main__":
    # 测试代码
    logger.info("测试一致性增强器...")
    
    # 创建测试帧
    frame1 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    frame2 = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    flow = np.random.randn(480, 640, 2).astype(np.float32)
    
    # 测试基础增强器
    enhancer = ConsistencyEnhancer(flow_weight=0.3, temporal_window=3)
    enhanced = enhancer.enhance_frame(frame2, frame1, flow)
    logger.info(f"基础增强器输出形状: {enhanced.shape}")
    
    # 测试自适应增强器
    adaptive_enhancer = AdaptiveConsistencyEnhancer(flow_weight=0.3, temporal_window=3)
    enhanced_adaptive = adaptive_enhancer.enhance_frame(frame2, frame1, flow)
    logger.info(f"自适应增强器输出形状: {enhanced_adaptive.shape}")
    
    logger.success("一致性增强器测试完成")
