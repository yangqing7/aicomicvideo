# 项目配置文件和脚本模板

本文档包含所有需要创建的配置文件和脚本的完整内容。

## 1. requirements.txt

**文件路径**：`/root/ai_comic_service/requirements.txt`

```txt
# AnimeGAN Video Style Transfer
# Python依赖包列表

# 深度学习框架
torch>=2.0.0
torchvision>=0.15.0

# 视频和图像处理
opencv-python>=4.8.0
opencv-contrib-python>=4.8.0
pillow>=10.0.0

# 数值计算
numpy>=1.24.0,<2.0.0

# 配置文件
pyyaml>=6.0

# 进度条
tqdm>=4.65.0

# 文件下载工具
gdown>=4.7.1
requests>=2.31.0

# 科学计算（可选，用于高级图像处理）
scipy>=1.11.0

# 日志
loguru>=0.7.0

# 图像质量评估（可选）
scikit-image>=0.21.0

# 视频编解码增强（可选）
imageio>=2.31.0
imageio-ffmpeg>=0.4.9
```

---

## 2. config.yaml

**文件路径**：`/root/ai_comic_service/config/config.yaml`

```yaml
# AnimeGAN视频风格转换配置文件

# 模型配置
model:
  animegan:
    # 风格选择: Hayao (宫崎骏), Shinkai (新海诚), Paprika (今敏)
    style: "Hayao"
    model_path: "models/animegan/generator_Hayao.pth"
    
  raft:
    model_path: "models/raft/raft-things.pth"
    small: false  # 是否使用小模型

# 视频处理配置
video:
  input_dir: "input"
  output_dir: "output"
  temp_dir: "temp"
  
  # 视频参数
  target_fps: 24  # 目标帧率，降低可提升速度
  target_resolution: [720, 1280]  # [height, width]，null表示保持原分辨率
  
  # 编码参数
  codec: "mp4v"  # 视频编码器: mp4v, avc1, h264
  quality: 95  # 输出质量 (0-100)

# 一致性增强配置
consistency:
  enable_optical_flow: true  # 是否启用光流一致性
  flow_weight: 0.3  # 光流权重 (0-1)，越大一致性越强但可能损失细节
  temporal_window: 3  # 时间窗口大小，用于平滑
  enable_smoothing: true  # 是否启用后处理平滑
  smoothing_kernel: 5  # 平滑核大小

# 性能配置
performance:
  device: "cuda"  # 设备: cuda 或 cpu
  batch_size: 4  # 批处理大小，根据显存调整
  num_workers: 4  # 数据加载线程数
  pin_memory: true  # 是否使用固定内存
  
  # 内存优化
  clear_cache: true  # 是否定期清理缓存
  cache_interval: 100  # 每处理多少帧清理一次

# 日志配置
logging:
  level: "INFO"  # 日志级别: DEBUG, INFO, WARNING, ERROR
  save_log: true  # 是否保存日志文件
  log_dir: "logs"  # 日志目录
```

---

## 3. download_models.py

**文件路径**：`/root/ai_comic_service/scripts/download_models.py`

```python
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
MODELS_CONFIG = {
    "animegan": {
        "Hayao": {
            "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.0/generator_Hayao.pth",
            "path": "models/animegan/generator_Hayao.pth",
            "size": "8.5 MB"
        },
        "Shinkai": {
            "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.0/generator_Shinkai.pth",
            "path": "models/animegan/generator_Shinkai.pth",
            "size": "8.5 MB"
        },
        "Paprika": {
            "url": "https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.0/generator_Paprika.pth",
            "path": "models/animegan/generator_Paprika.pth",
            "size": "8.5 MB"
        }
    },
    "raft": {
        "raft-things": {
            "url": "https://drive.google.com/uc?id=1ZINFOID_01Q",
            "path": "models/raft/raft-things.pth",
            "size": "~100 MB",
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
```

---

## 4. setup_environment.sh

**文件路径**：`/root/ai_comic_service/scripts/setup_environment.sh`

```bash
#!/bin/bash
# 环境配置脚本

set -e  # 遇到错误立即退出

echo "================================"
echo "AnimeGAN视频风格转换环境配置"
echo "================================"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_ROOT="/root/ai_comic_service"
cd "$PROJECT_ROOT"

echo -e "\n${GREEN}[1/6] 检查Python版本${NC}"
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "当前Python版本: $python_version"

if [[ ! "$python_version" =~ ^3\.(8|9|10|11|12) ]]; then
    echo -e "${RED}错误: 需要Python 3.8-3.12${NC}"
    exit 1
fi

echo -e "\n${GREEN}[2/6] 创建项目目录结构${NC}"
mkdir -p config models/animegan models/raft src scripts input output temp logs aidoc

echo "目录结构:"
tree -L 2 -d || ls -R

echo -e "\n${GREEN}[3/6] 创建虚拟环境${NC}"
if [ -d "venv" ]; then
    echo "虚拟环境已存在"
    read -p "是否重新创建？(y/n): " recreate
    if [ "$recreate" = "y" ]; then
        rm -rf venv
        python3 -m venv venv
    fi
else
    python3 -m venv venv
fi

echo -e "\n${GREEN}[4/6] 激活虚拟环境${NC}"
source venv/bin/activate

echo -e "\n${GREEN}[5/6] 升级pip${NC}"
pip install --upgrade pip

echo -e "\n${GREEN}[6/6] 安装依赖包${NC}"
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo -e "${GREEN}依赖安装完成${NC}"
else
    echo -e "${RED}错误: requirements.txt 不存在${NC}"
    exit 1
fi

echo -e "\n${GREEN}验证安装${NC}"
echo "PyTorch版本:"
python -c "import torch; print(torch.__version__)"

echo "CUDA可用:"
python -c "import torch; print(torch.cuda.is_available())"

if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
    echo "CUDA版本:"
    python -c "import torch; print(torch.version.cuda)"
    echo "GPU设备:"
    python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
fi

echo "OpenCV版本:"
python -c "import cv2; print(cv2.__version__)"

echo -e "\n${GREEN}================================${NC}"
echo -e "${GREEN}环境配置完成！${NC}"
echo -e "${GREEN}================================${NC}"

echo -e "\n下一步操作:"
echo "1. 激活虚拟环境: source venv/bin/activate"
echo "2. 下载模型: python scripts/download_models.py"
echo "3. 运行demo: python scripts/run_demo.py --input input/test.mp4 --output output/result.mp4"

echo -e "\n${YELLOW}提示: 记得将测试视频放到 input/ 目录${NC}"
```

---

## 5. run_demo.py

**文件路径**：`/root/ai_comic_service/scripts/run_demo.py`

```python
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
        choices=["Hayao", "Shinkai", "Paprika"],
        default="Hayao",
        help="风格选择: Hayao(宫崎骏), Shinkai(新海诚), Paprika(今敏)"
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
    
    animegan_model = PROJECT_ROOT / f"models/animegan/generator_{style}.pth"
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
    
    # TODO: 这里应该调用实际的视频处理代码
    # 由于我们在architect模式，只能提供框架
    logger.warning("\n注意: 这是demo脚本框架")
    logger.warning("实际的视频处理代码需要在code模式下实现")
    logger.info("\n建议的实现步骤:")
    logger.info("1. 导入 VideoProcessor 类")
    logger.info("2. 初始化处理器")
    logger.info("3. 调用 process_video() 方法")
    logger.info("4. 保存结果")
    
    # 示例代码（需要实际实现）
    logger.info("\n示例代码:")
    logger.info("""
    from src.video_processor import VideoProcessor
    
    processor = VideoProcessor(
        animegan_model_path=f"models/animegan/generator_{args.style}.pth",
        raft_model_path="models/raft/raft-things.pth",
        device=args.device,
        batch_size=args.batch_size
    )
    
    processor.process_video(
        input_path=str(input_path),
        output_path=str(output_path),
        target_fps=args.fps,
        target_resolution=args.resolution,
        enable_flow=args.enable_flow,
        flow_weight=args.flow_weight,
        temporal_window=args.temporal_window
    )
    """)
    
    logger.success("\nDemo脚本执行完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

---

## 6. README.md

**文件路径**：`/root/ai_comic_service/README.md`

```markdown
# AnimeGAN视频风格转换项目

基于AnimeGANv3和光流一致性的视频风格转换系统，可将实景视频转换为动漫风格。

## 特性

- 🎨 支持多种动漫风格（宫崎骏、新海诚、今敏）
- 🎬 视频帧间一致性保证
- ⚡ GPU加速处理
- 🔧 灵活的参数配置
- 📊 处理进度实时显示

## 快速开始

### 1. 环境配置

```bash
cd /root/ai_comic_service
bash scripts/setup_environment.sh
source venv/bin/activate
```

### 2. 下载模型

```bash
python scripts/download_models.py
```

### 3. 运行Demo

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --style Hayao
```

## 文档

- [部署指南](aidoc/deployment-guide.md) - 详细的部署和配置说明
- [方案规划](aidoc/video-style-transfer-plan.md) - 技术方案和架构设计
- [时间成本分析](aidoc/sd-controlnet-time-cost-analysis.md) - 不同方案的对比分析

## 项目结构

```
ai_comic_service/
├── aidoc/              # 文档
├── config/             # 配置文件
├── models/             # 模型文件
├── src/                # 源代码
├── scripts/            # 脚本
├── input/              # 输入视频
├── output/             # 输出结果
└── temp/               # 临时文件
```

## 系统要求

- Python 3.8-3.12
- CUDA 11.0+ (推荐)
- 6GB+ GPU显存 (推荐12GB+)

## 许可证

MIT License
```

---

## 使用说明

由于Architect模式只能编辑Markdown文件，你需要：

1. **切换到Code模式**来创建这些文件
2. 或者**手动复制**上述内容到对应的文件中

### 创建文件的顺序建议：

1. 先创建 `requirements.txt`
2. 然后创建 `config/config.yaml`
3. 接着创建 `scripts/download_models.py`
4. 再创建 `scripts/setup_environment.sh`
5. 最后创建 `scripts/run_demo.py` 和 `README.md`

### 快速创建命令（在终端中执行）：

```bash
cd /root/ai_comic_service

# 创建requirements.txt
cat > requirements.txt << 'EOF'
# 将上面的requirements.txt内容粘贴到这里
EOF

# 创建config.yaml
mkdir -p config
cat > config/config.yaml << 'EOF'
# 将上面的config.yaml内容粘贴到这里
EOF

# 其他文件类似...
```

或者，我可以切换到Code模式来帮你创建这些文件。
