"""
光流处理模块
使用RAFT模型计算光流，用于视频帧间一致性增强
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Optional, Union
from loguru import logger


class RAFTOpticalFlow:
    """RAFT光流计算类"""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        初始化RAFT光流计算器
        
        Args:
            model_path: RAFT模型路径
            device: 设备 ('cpu' 或 'cuda')
        """
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.model = None
        
        # 加载模型
        self._load_model()
    
    def _load_model(self):
        """加载RAFT模型"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        logger.info(f"加载RAFT模型: {self.model_path}")
        
        try:
            # 导入RAFT模型（需要RAFT的实现）
            # 这里使用简化版本，实际使用时需要完整的RAFT实现
            from .raft_core import RAFT
            
            # 加载模型
            self.model = RAFT()
            checkpoint = torch.load(str(self.model_path), map_location=self.device)
            
            # 加载权重
            if 'model' in checkpoint:
                self.model.load_state_dict(checkpoint['model'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.success("RAFT模型加载成功")
            
        except ImportError:
            logger.warning("RAFT核心模块未找到，使用OpenCV光流作为替代")
            self.model = None
        except Exception as e:
            logger.error(f"RAFT模型加载失败: {e}")
            logger.warning("将使用OpenCV光流作为替代")
            self.model = None
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        预处理图像
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            预处理后的张量
        """
        # BGR转RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 转换为float32并归一化到[0, 1]
        image = image.astype(np.float32) / 255.0
        
        # HWC -> CHW
        image = torch.from_numpy(image.transpose(2, 0, 1))
        
        # 添加batch维度
        image = image.unsqueeze(0)
        
        return image.to(self.device)
    
    def compute_flow_raft(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """
        使用RAFT计算光流
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            
        Returns:
            光流 (H, W, 2)
        """
        if self.model is None:
            raise RuntimeError("RAFT模型未加载")
        
        # 预处理
        img1 = self.preprocess(frame1)
        img2 = self.preprocess(frame2)
        
        # 计算光流
        with torch.no_grad():
            flow = self.model(img1, img2)
        
        # 转换为numpy
        flow = flow[0].cpu().numpy().transpose(1, 2, 0)
        
        return flow
    
    def compute_flow_opencv(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """
        使用OpenCV计算光流（Farneback算法）
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            
        Returns:
            光流 (H, W, 2)
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        return flow
    
    def compute_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """
        计算光流（自动选择方法）
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            
        Returns:
            光流 (H, W, 2)
        """
        if self.model is not None:
            try:
                return self.compute_flow_raft(frame1, frame2)
            except Exception as e:
                logger.warning(f"RAFT光流计算失败: {e}，使用OpenCV替代")
                return self.compute_flow_opencv(frame1, frame2)
        else:
            return self.compute_flow_opencv(frame1, frame2)
    
    def warp_frame(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """
        使用光流扭曲帧
        
        Args:
            frame: 输入帧
            flow: 光流
            
        Returns:
            扭曲后的帧
        """
        h, w = frame.shape[:2]
        
        # 创建网格
        flow_map = np.zeros((h, w, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(w)
        flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
        
        # 添加光流
        flow_map += flow
        
        # 扭曲
        warped = cv2.remap(
            frame,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return warped
    
    def visualize_flow(self, flow: np.ndarray) -> np.ndarray:
        """
        可视化光流
        
        Args:
            flow: 光流
            
        Returns:
            可视化图像
        """
        # 计算光流的幅度和角度
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # 创建HSV图像
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2  # 色调表示方向
        hsv[..., 1] = 255  # 饱和度
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # 亮度表示幅度
        
        # 转换为BGR
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return bgr


class SimpleOpticalFlow:
    """简单的光流计算类（仅使用OpenCV）"""
    
    def __init__(self, device: str = 'cpu'):
        """
        初始化简单光流计算器
        
        Args:
            device: 设备（此实现不使用GPU）
        """
        logger.info("使用OpenCV Farneback光流算法")
    
    def compute_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """
        计算光流
        
        Args:
            frame1: 第一帧
            frame2: 第二帧
            
        Returns:
            光流 (H, W, 2)
        """
        # 转换为灰度图
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # 计算光流
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        return flow
    
    def warp_frame(self, frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
        """
        使用光流扭曲帧
        
        Args:
            frame: 输入帧
            flow: 光流
            
        Returns:
            扭曲后的帧
        """
        h, w = frame.shape[:2]
        
        # 创建网格
        flow_map = np.zeros((h, w, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(w)
        flow_map[:, :, 1] = np.arange(h)[:, np.newaxis]
        
        # 添加光流
        flow_map += flow
        
        # 扭曲
        warped = cv2.remap(
            frame,
            flow_map[:, :, 0],
            flow_map[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        
        return warped
    
    def visualize_flow(self, flow: np.ndarray) -> np.ndarray:
        """
        可视化光流
        
        Args:
            flow: 光流
            
        Returns:
            可视化图像
        """
        # 计算光流的幅度和角度
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # 创建HSV图像
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = angle * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        
        # 转换为BGR
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return bgr


def load_optical_flow_model(model_path: Optional[str] = None, 
                            device: str = 'cpu') -> Union[RAFTOpticalFlow, SimpleOpticalFlow]:
    """
    加载光流模型的便捷函数
    
    Args:
        model_path: RAFT模型路径，None表示使用OpenCV
        device: 设备
        
    Returns:
        光流计算器
    """
    if model_path is None:
        logger.info("使用OpenCV光流")
        return SimpleOpticalFlow(device)
    else:
        logger.info("尝试加载RAFT模型")
        try:
            return RAFTOpticalFlow(model_path, device)
        except Exception as e:
            logger.warning(f"RAFT模型加载失败: {e}")
            logger.info("回退到OpenCV光流")
            return SimpleOpticalFlow(device)


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) < 3:
        print("用法: python optical_flow.py <image1> <image2> [output_flow_vis]")
        sys.exit(1)
    
    image1_path = sys.argv[1]
    image2_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "flow_visualization.png"
    
    # 读取图像
    frame1 = cv2.imread(image1_path)
    frame2 = cv2.imread(image2_path)
    
    if frame1 is None or frame2 is None:
        print("无法读取图像")
        sys.exit(1)
    
    # 计算光流
    flow_model = SimpleOpticalFlow()
    flow = flow_model.compute_flow(frame1, frame2)
    
    # 可视化
    flow_vis = flow_model.visualize_flow(flow)
    cv2.imwrite(output_path, flow_vis)
    
    logger.success(f"光流可视化已保存到: {output_path}")
