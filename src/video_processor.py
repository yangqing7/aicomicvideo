"""
视频处理主流程模块
整合AnimeGAN推理、光流计算和一致性增强，完成视频风格转换
"""

import cv2
import numpy as np
import time
from pathlib import Path
from typing import Optional, Callable
from tqdm import tqdm
from loguru import logger

from .animegan_inference import AnimeGANInference, load_animegan_model
from .optical_flow import SimpleOpticalFlow, load_optical_flow_model
from .consistency_enhancer import ConsistencyEnhancer, create_consistency_enhancer
from .utils import (
    load_video_info, 
    create_video_writer, 
    get_device,
    format_time
)


class VideoProcessor:
    """视频处理器"""
    
    def __init__(self,
                 animegan_model_path: str,
                 raft_model_path: Optional[str] = None,
                 device: str = 'cpu',
                 batch_size: int = 1):
        """
        初始化视频处理器
        
        Args:
            animegan_model_path: AnimeGAN模型路径
            raft_model_path: RAFT模型路径（可选）
            device: 设备 ('cpu' 或 'cuda')
            batch_size: 批处理大小（当前版本暂不支持批处理）
        """
        self.device = device
        self.batch_size = batch_size
        
        logger.info("初始化视频处理器...")
        
        # 加载AnimeGAN模型
        logger.info("加载AnimeGAN模型...")
        self.animegan = load_animegan_model(animegan_model_path, device)
        
        # 加载光流模型
        logger.info("加载光流模型...")
        self.optical_flow = load_optical_flow_model(raft_model_path, device)
        
        # 一致性增强器（稍后初始化）
        self.consistency_enhancer = None
        
        logger.success("视频处理器初始化完成")
    
    def process_video(self,
                     input_path: str,
                     output_path: str,
                     target_fps: Optional[float] = None,
                     target_resolution: Optional[int] = None,
                     enable_flow: bool = True,
                     flow_weight: float = 0.3,
                     temporal_window: int = 3,
                     enhancer_type: str = 'basic',
                     progress_callback: Optional[Callable] = None):
        """
        处理视频
        
        Args:
            input_path: 输入视频路径
            output_path: 输出视频路径
            target_fps: 目标帧率（None表示保持原帧率）
            target_resolution: 目标分辨率高度（None表示保持原分辨率）
            enable_flow: 是否启用光流一致性
            flow_weight: 光流权重
            temporal_window: 时间窗口大小
            enhancer_type: 增强器类型
            progress_callback: 进度回调函数
        """
        logger.info("="*60)
        logger.info("开始视频处理")
        logger.info("="*60)
        
        # 加载视频信息
        video_info = load_video_info(input_path)
        
        # 确定输出参数
        output_fps = target_fps if target_fps else video_info['fps']
        
        # 打开视频
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {input_path}")
        
        # 读取第一帧以确定尺寸
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("无法读取视频帧")
        
        # 确定输出尺寸
        if target_resolution:
            h, w = first_frame.shape[:2]
            scale = target_resolution / h
            output_width = int(w * scale)
            output_height = target_resolution
        else:
            output_height, output_width = first_frame.shape[:2]
        
        # 重置视频到开始
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # 创建输出视频写入器
        logger.info(f"输出视频: {output_width}x{output_height}, {output_fps:.2f}fps")
        writer = create_video_writer(output_path, output_fps, output_width, output_height)
        
        # 初始化一致性增强器
        if enable_flow:
            self.consistency_enhancer = create_consistency_enhancer(
                enhancer_type=enhancer_type,
                flow_weight=flow_weight,
                temporal_window=temporal_window
            )
        else:
            self.consistency_enhancer = None
        
        # 处理视频帧
        frame_count = int(video_info['frame_count'])
        processed_count = 0
        
        prev_frame = None
        prev_stylized = None
        
        start_time = time.time()
        
        logger.info(f"开始处理 {frame_count} 帧...")
        
        with tqdm(total=frame_count, desc="处理进度") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 调整大小
                if target_resolution:
                    frame = cv2.resize(frame, (output_width, output_height))
                
                # AnimeGAN风格转换
                stylized_frame = self.animegan.inference(frame)
                
                # 一致性增强
                if enable_flow and self.consistency_enhancer and prev_frame is not None:
                    # 计算光流
                    flow = self.optical_flow.compute_flow(prev_frame, frame)
                    
                    # 增强一致性
                    stylized_frame = self.consistency_enhancer.enhance_frame(
                        stylized_frame,
                        prev_stylized,
                        flow
                    )
                
                # 写入输出
                writer.write(stylized_frame)
                
                # 更新前一帧
                prev_frame = frame.copy()
                prev_stylized = stylized_frame.copy()
                
                # 更新进度
                processed_count += 1
                pbar.update(1)
                
                # 调用进度回调
                if progress_callback:
                    progress_callback(processed_count, frame_count)
                
                # 每100帧输出一次统计
                if processed_count % 100 == 0:
                    elapsed = time.time() - start_time
                    fps = processed_count / elapsed
                    eta = (frame_count - processed_count) / fps if fps > 0 else 0
                    logger.info(f"已处理 {processed_count}/{frame_count} 帧, "
                              f"速度: {fps:.2f} fps, 预计剩余: {format_time(eta)}")
        
        # 释放资源
        cap.release()
        writer.release()
        
        # 统计信息
        total_time = time.time() - start_time
        avg_fps = processed_count / total_time if total_time > 0 else 0
        
        logger.info("="*60)
        logger.success("视频处理完成！")
        logger.info(f"总帧数: {processed_count}")
        logger.info(f"总耗时: {format_time(total_time)}")
        logger.info(f"平均速度: {avg_fps:.2f} fps")
        logger.info(f"输出文件: {output_path}")
        logger.info("="*60)
    
    def process_video_with_preview(self,
                                   input_path: str,
                                   output_path: str,
                                   preview_interval: int = 30,
                                   **kwargs):
        """
        处理视频并显示预览
        
        Args:
            input_path: 输入视频路径
            output_path: 输出视频路径
            preview_interval: 预览间隔（帧数）
            **kwargs: 其他参数传递给process_video
        """
        # TODO: 实现预览功能
        logger.warning("预览功能暂未实现，将直接处理视频")
        self.process_video(input_path, output_path, **kwargs)


class BatchVideoProcessor:
    """批量视频处理器"""
    
    def __init__(self,
                 animegan_model_path: str,
                 raft_model_path: Optional[str] = None,
                 device: str = 'cpu'):
        """
        初始化批量视频处理器
        
        Args:
            animegan_model_path: AnimeGAN模型路径
            raft_model_path: RAFT模型路径
            device: 设备
        """
        self.processor = VideoProcessor(
            animegan_model_path=animegan_model_path,
            raft_model_path=raft_model_path,
            device=device
        )
    
    def process_videos(self,
                      input_paths: list,
                      output_dir: str,
                      **kwargs):
        """
        批量处理视频
        
        Args:
            input_paths: 输入视频路径列表
            output_dir: 输出目录
            **kwargs: 其他参数传递给process_video
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"批量处理 {len(input_paths)} 个视频...")
        
        for i, input_path in enumerate(input_paths, 1):
            logger.info(f"\n处理第 {i}/{len(input_paths)} 个视频: {input_path}")
            
            # 生成输出路径
            input_name = Path(input_path).stem
            output_path = output_dir / f"{input_name}_stylized.mp4"
            
            try:
                self.processor.process_video(input_path, str(output_path), **kwargs)
            except Exception as e:
                logger.error(f"处理失败: {e}")
                continue
        
        logger.success(f"批量处理完成！输出目录: {output_dir}")


def process_single_video(input_path: str,
                        output_path: str,
                        model_path: str,
                        device: str = 'cpu',
                        **kwargs):
    """
    处理单个视频的便捷函数
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径
        model_path: AnimeGAN模型路径
        device: 设备
        **kwargs: 其他参数
    """
    processor = VideoProcessor(
        animegan_model_path=model_path,
        device=device
    )
    
    processor.process_video(input_path, output_path, **kwargs)


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) < 4:
        print("用法: python video_processor.py <model_path> <input_video> <output_video>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    input_video = sys.argv[2]
    output_video = sys.argv[3]
    
    logger.info("开始视频处理测试...")
    
    process_single_video(
        input_path=input_video,
        output_path=output_video,
        model_path=model_path,
        device='cpu',
        enable_flow=True,
        flow_weight=0.3,
        temporal_window=3
    )
    
    logger.success("测试完成！")
