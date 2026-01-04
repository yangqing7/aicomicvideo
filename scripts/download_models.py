#!/usr/bin/env python3
"""
模型下载脚本
自动下载AnimeGAN和RAFT模型文件
"""

import os
import sys
import requests
import gdown
from pathlib import Path
from tqdm import tqdm
from loguru import logger

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 模型下载配置
# 模型下载配置
MODELS_CONFIG = {
    "animegan": {
        "Hayao": {
            "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.pb",
            "path": "models/animegan/AnimeGANv3_Hayao_36.pb",
            "size": "3.99 MB"
        },
        "Shinkai": {
            "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Shinkai_37.pb",
            "path": "models/animegan/AnimeGANv3_Shinkai_37.pb",
            "size": "3.99 MB"
        }
    },
    "raft": {
        "raft-things": {
            "url": "https://drive.google.com/uc?id=1xJ-2hxIGlu5xFKvPjZu4IG-UwxCYeI7h",
            "path": "models/raft/raft-things.pth",
            "size": "20.1 MB",
            "use_gdown": True
        }
    }
}

def download_file(url: str, output_path: str, use_gdown: bool = False) -> bool:
    """
    下载文件
    
    Args:
        url: 下载链接
        output_path: 输出路径
        use_gdown: 是否使用gdown（用于Google Drive）
    
    Returns:
        是否下载成功
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 如果文件已存在，询问是否覆盖
    if output_path.exists():
        logger.info(f"文件已存在: {output_path}")
        response = input("是否重新下载？(y/n): ")
        if response.lower() != 'y':
            return True
    
    try:
        if use_gdown:
            logger.info(f"使用gdown下载: {output_path.name}")
            gdown.download(url, str(output_path), quiet=False)
        else:
            logger.info(f"下载: {output_path.name}")
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
        
        logger.success(f"下载完成: {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"下载失败: {e}")
        if output_path.exists():
            output_path.unlink()
        return False


def verify_model(model_path: str) -> bool:
    """
    验证模型文件
    
    Args:
        model_path: 模型路径
    
    Returns:
        是否有效
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        logger.error(f"模型文件不存在: {model_path}")
        return False
    
    file_size = model_path.stat().st_size
    if file_size < 1024 * 1024:  # 小于1MB
        logger.error(f"模型文件太小，可能损坏: {model_path}")
        return False
    
    logger.success(f"模型文件有效: {model_path} ({file_size / 1024 / 1024:.2f} MB)")
    return True


def main():
    """主函数"""
    logger.info("开始下载模型文件...")
    logger.info(f"项目根目录: {PROJECT_ROOT}")
    
    os.chdir(PROJECT_ROOT)
    
    # 创建模型目录
    Path("models/animegan").mkdir(parents=True, exist_ok=True)
    Path("models/raft").mkdir(parents=True, exist_ok=True)
    
    success_count = 0
    total_count = 0
    
    # 下载AnimeGAN模型
    logger.info("\n=== 下载AnimeGAN模型 ===")
    for style, config in MODELS_CONFIG["animegan"].items():
        total_count += 1
        logger.info(f"\n下载 {style} 风格模型 ({config['size']})...")
        
        if download_file(config["url"], config["path"]):
            if verify_model(config["path"]):
                success_count += 1
    
    # 下载RAFT模型
    logger.info("\n=== 下载RAFT光流模型 ===")
    for model_name, config in MODELS_CONFIG["raft"].items():
        total_count += 1
        logger.info(f"\n下载 {model_name} 模型 ({config['size']})...")
        
        use_gdown = config.get("use_gdown", False)
        if download_file(config["url"], config["path"], use_gdown):
            if verify_model(config["path"]):
                success_count += 1
    
    # 总结
    logger.info("\n" + "="*50)
    logger.info(f"下载完成: {success_count}/{total_count} 个模型")
    
    if success_count == total_count:
        logger.success("所有模型下载成功！")
        return 0
    else:
        logger.warning(f"有 {total_count - success_count} 个模型下载失败")
        logger.info("你可以手动下载失败的模型文件")
        return 1


if __name__ == "__main__":
    sys.exit(main())
