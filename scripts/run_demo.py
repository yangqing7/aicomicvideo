#!/usr/bin/env python3
"""
视频风格转换Demo脚本
"""

import os
import sys
import argparse
from pathlib import Path
from loguru import logger

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="AnimeGAN视频风格转换",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基础使用
  python run_demo.py --input input/test.mp4 --output output/result.mp4
  
  # 指定风格
  python run_demo.py --input input/test.mp4 --output output/result.mp4 --style Shinkai
  
  # 调整一致性
  python run_demo.py --input input/test.mp4 --output output/result.mp4 --flow-weight 0.5
  
  # CPU模式
  python run_demo.py --input input/test.mp4 --output output/result.mp4 --device cpu
        """
    )
    
    # 必需参数
    parser.add_argument("--input", "-i", required=True, help="输入视频路径")
    parser.add_argument("--output", "-o", required=True, help="输出视频路径")
    
    # 模型参数
    parser.add_argument(
        "--style", "-s",
        choices=["Hayao", "Shinkai"],
        default="Hayao",
        help="风格选择: Hayao(宫崎骏), Shinkai(新海诚)"
    )
    
    # 视频参数
    parser.add_argument("--fps", type=int, default=24, help="目标帧率")
    parser.add_argument("--resolution", type=int, default=720, help="目标分辨率高度")
    
    # 一致性参数
    parser.add_argument("--enable-flow", action="store_true", default=True, help="启用光流一致性")
    parser.add_argument("--no-flow", dest="enable_flow", action="store_false", help="禁用光流一致性")
    parser.add_argument("--flow-weight", type=float, default=0.3, help="光流权重 (0-1)")
    parser.add_argument("--temporal-window", type=int, default=3, help="时间窗口大小")
    
    # 性能参数
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="设备选择")
    parser.add_argument("--batch-size", type=int, default=4, help="批处理大小")
    
    # 其他参数
    parser.add_argument("--config", help="配置文件路径")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    
    return parser.parse_args()


def check_environment():
    """检查环境"""
    logger.info("检查环境...")
    
    # 检查PyTorch
    try:
        import torch
        logger.info(f"PyTorch版本: {torch.__version__}")
        logger.info(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA版本: {torch.version.cuda}")
            logger.info(f"GPU设备: {torch.cuda.get_device_name(0)}")
    except ImportError:
        logger.error("PyTorch未安装")
        return False
    
    # 检查OpenCV
    try:
        import cv2
        logger.info(f"OpenCV版本: {cv2.__version__}")
    except ImportError:
        logger.error("OpenCV未安装")
        return False
    
    return True


def check_models(style: str):
    """检查模型文件"""
    logger.info("检查模型文件...")
    
    # AnimeGANv3使用.pb格式（TensorFlow）
    style_map = {
        "Hayao": "AnimeGANv3_Hayao_36.pb",
        "Shinkai": "AnimeGANv3_Shinkai_37.pb",
    }
    
    animegan_model = PROJECT_ROOT / f"models/animegan/{style_map.get(style, f'AnimeGANv3_{style}_36.pb')}"
    raft_model = PROJECT_ROOT / "models/raft/raft-things.pth"
    
    missing_models = []
    
    if not animegan_model.exists():
        missing_models.append(str(animegan_model))
    else:
        logger.info(f"✓ AnimeGAN模型: {animegan_model}")
    
    if not raft_model.exists():
        missing_models.append(str(raft_model))
    else:
        logger.info(f"✓ RAFT模型: {raft_model}")
    
    if missing_models:
        logger.error("缺少模型文件:")
        for model in missing_models:
            logger.error(f"  - {model}")
        logger.info("\n请运行: python scripts/download_models.py")
        return False
    
    return True


def main():
    """主函数"""
    args = parse_args()
    
    # 配置日志
    logger.remove()
    log_level = "DEBUG" if args.verbose else "INFO"
    logger.add(sys.stderr, level=log_level)
    
    logger.info("="*50)
    logger.info("AnimeGAN视频风格转换")
    logger.info("="*50)
    
    # 检查环境
    if not check_environment():
        logger.error("环境检查失败")
        return 1
    
    # 检查模型
    if not check_models(args.style):
        logger.error("模型检查失败")
        return 1
    
    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"输入文件不存在: {input_path}")
        return 1
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 显示配置
    logger.info("\n配置信息:")
    logger.info(f"  输入: {input_path}")
    logger.info(f"  输出: {output_path}")
    logger.info(f"  风格: {args.style}")
    logger.info(f"  设备: {args.device}")
    logger.info(f"  批处理大小: {args.batch_size}")
    logger.info(f"  目标FPS: {args.fps}")
    logger.info(f"  目标分辨率: {args.resolution}p")
    logger.info(f"  光流一致性: {'启用' if args.enable_flow else '禁用'}")
    if args.enable_flow:
        logger.info(f"  光流权重: {args.flow_weight}")
        logger.info(f"  时间窗口: {args.temporal_window}")
    
    # 导入视频处理模块
    try:
        from src.video_processor import VideoProcessor
        
        # 获取模型路径
        style_map = {
            "Hayao": "AnimeGANv3_Hayao_36.pb",
            "Shinkai": "AnimeGANv3_Shinkai_37.pb",
        }
        animegan_model_path = PROJECT_ROOT / f"models/animegan/{style_map[args.style]}"
        raft_model_path = PROJECT_ROOT / "models/raft/raft-things.pth" if args.enable_flow else None
        
        # 创建视频处理器
        logger.info("\n初始化视频处理器...")
        processor = VideoProcessor(
            animegan_model_path=str(animegan_model_path),
            raft_model_path=str(raft_model_path) if raft_model_path else None,
            device=args.device,
            batch_size=args.batch_size
        )
        
        # 处理视频
        logger.info("\n开始处理视频...")
        processor.process_video(
            input_path=str(input_path),
            output_path=str(output_path),
            target_fps=args.fps,
            target_resolution=args.resolution,
            enable_flow=args.enable_flow,
            flow_weight=args.flow_weight,
            temporal_window=args.temporal_window
        )
        
        logger.success("\n视频处理完成！")
        logger.info(f"输出文件: {output_path}")
        return 0
        
    except Exception as e:
        logger.error(f"\n视频处理失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
