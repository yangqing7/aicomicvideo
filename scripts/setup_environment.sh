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
tree -L 2 -d 2>/dev/null || ls -R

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

if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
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
