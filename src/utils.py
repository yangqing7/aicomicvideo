"""
工具函数模块
提供视频处理、图像处理等通用工具函数
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, Optional, List
from loguru import logger


def load_video_info(video_path: str) -> dict:
    """
    加载视频信息
    
    Args:
        video_path: 视频路径
        
    Returns:
        包含视频信息的字典
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    
    logger.info(f"视频信息: {info['width']}x{info['height']}, "
                f"{info['fps']:.2f}fps, {info['frame_count']}帧, "
                f"{info['duration']:.2f}秒")
    
    return info


def read_video_frames(video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """
    读取视频所有帧
    
    Args:
        video_path: 视频路径
        max_frames: 最大读取帧数，None表示读取全部
        
    Returns:
        帧列表
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frames.append(frame)
        frame_idx += 1
        
        if max_frames and frame_idx >= max_frames:
            break
    
    cap.release()
    logger.info(f"读取了 {len(frames)} 帧")
    
    return frames


def write_video_frames(frames: List[np.ndarray], output_path: str, 
                       fps: float = 24.0, codec: str = 'mp4v') -> None:
    """
    将帧列表写入视频文件
    
    Args:
        frames: 帧列表
        output_path: 输出视频路径
        fps: 帧率
        codec: 视频编码器
    """
    if not frames:
        raise ValueError("帧列表为空")
    
    height, width = frames[0].shape[:2]
    
    # 创建输出目录
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()
    logger.success(f"视频已保存到: {output_path}")


def resize_frame(frame: np.ndarray, target_size: Tuple[int, int], 
                 keep_aspect_ratio: bool = True) -> np.ndarray:
    """
    调整帧大小
    
    Args:
        frame: 输入帧
        target_size: 目标大小 (width, height)
        keep_aspect_ratio: 是否保持宽高比
        
    Returns:
        调整后的帧
    """
    if keep_aspect_ratio:
        h, w = frame.shape[:2]
        target_w, target_h = target_size
        
        # 计算缩放比例
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 调整大小
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 如果需要，添加padding
        if new_w != target_w or new_h != target_h:
            # 创建黑色背景
            result = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            # 计算居中位置
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            # 放置调整后的图像
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            return result
        
        return resized
    else:
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)


def normalize_frame(frame: np.ndarray, mean: List[float] = [0.485, 0.456, 0.406],
                    std: List[float] = [0.229, 0.224, 0.225]) -> np.ndarray:
    """
    归一化帧（用于神经网络输入）
    
    Args:
        frame: 输入帧 (BGR格式)
        mean: 均值
        std: 标准差
        
    Returns:
        归一化后的帧
    """
    # BGR转RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 归一化到[0, 1]
    frame = frame.astype(np.float32) / 255.0
    
    # 标准化
    frame = (frame - mean) / std
    
    return frame


def denormalize_frame(frame: np.ndarray, mean: List[float] = [0.485, 0.456, 0.406],
                      std: List[float] = [0.229, 0.224, 0.225]) -> np.ndarray:
    """
    反归一化帧（从神经网络输出转换回图像）
    
    Args:
        frame: 归一化的帧
        mean: 均值
        std: 标准差
        
    Returns:
        反归一化后的帧 (BGR格式)
    """
    # 反标准化
    frame = frame * std + mean
    
    # 裁剪到[0, 1]
    frame = np.clip(frame, 0, 1)
    
    # 转换到[0, 255]
    frame = (frame * 255).astype(np.uint8)
    
    # RGB转BGR
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    return frame


def frame_to_tensor(frame: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    """
    将帧转换为PyTorch张量
    
    Args:
        frame: 输入帧 (HWC格式)
        device: 设备
        
    Returns:
        张量 (1, C, H, W)
    """
    # HWC -> CHW
    tensor = torch.from_numpy(frame.transpose(2, 0, 1))
    
    # 添加batch维度
    tensor = tensor.unsqueeze(0)
    
    # 转换到指定设备
    tensor = tensor.to(device)
    
    return tensor


def tensor_to_frame(tensor: torch.Tensor) -> np.ndarray:
    """
    将PyTorch张量转换为帧
    
    Args:
        tensor: 输入张量 (1, C, H, W) 或 (C, H, W)
        
    Returns:
        帧 (HWC格式)
    """
    # 移除batch维度（如果有）
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # 转换到CPU并转为numpy
    frame = tensor.cpu().numpy()
    
    # CHW -> HWC
    frame = frame.transpose(1, 2, 0)
    
    return frame


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    计算两张图像的PSNR
    
    Args:
        img1: 图像1
        img2: 图像2
        
    Returns:
        PSNR值
    """
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    return psnr


def blend_frames(frame1: np.ndarray, frame2: np.ndarray, alpha: float) -> np.ndarray:
    """
    混合两帧
    
    Args:
        frame1: 第一帧
        frame2: 第二帧
        alpha: 混合权重 (0-1)，0表示完全使用frame1，1表示完全使用frame2
        
    Returns:
        混合后的帧
    """
    return cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)


def create_video_writer(output_path: str, fps: float, width: int, height: int,
                       codec: str = 'mp4v') -> cv2.VideoWriter:
    """
    创建视频写入器
    
    Args:
        output_path: 输出路径
        fps: 帧率
        width: 宽度
        height: 高度
        codec: 编码器
        
    Returns:
        视频写入器
    """
    # 创建输出目录
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        raise ValueError(f"无法创建视频写入器: {output_path}")
    
    return writer


def get_device(device_name: str = 'cuda') -> torch.device:
    """
    获取PyTorch设备
    
    Args:
        device_name: 设备名称 ('cuda' 或 'cpu')
        
    Returns:
        PyTorch设备对象
    """
    if device_name == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        logger.info("使用CPU")
    
    return device


def format_time(seconds: float) -> str:
    """
    格式化时间
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes}:{secs:02d}"


def estimate_processing_time(frame_count: int, fps: float, 
                            time_per_frame: float) -> str:
    """
    估算处理时间
    
    Args:
        frame_count: 总帧数
        fps: 帧率
        time_per_frame: 每帧处理时间（秒）
        
    Returns:
        估算时间字符串
    """
    total_time = frame_count * time_per_frame
    return format_time(total_time)
