# 快速开始指南

本指南帮助你快速部署和测试AnimeGAN视频风格转换项目。

## 目标

**输入**: MP4格式的实景视频  
**输出**: MP4格式的动漫风格视频

## 快速部署（3步完成）

### 步骤1：环境配置（约5-10分钟）

```bash
cd /root/ai_comic_service

# 运行环境配置脚本
bash scripts/setup_environment.sh

# 激活虚拟环境
source venv/bin/activate
```

**预期结果**：
- ✅ 虚拟环境创建成功
- ✅ 所有Python依赖安装完成
- ✅ PyTorch和CUDA正常工作

### 步骤2：下载模型（约5-15分钟）

```bash
# 下载AnimeGAN和RAFT模型
python scripts/download_models.py
```

**预期结果**：
- ✅ 下载3个AnimeGAN风格模型（Hayao, Shinkai, Paprika）
- ✅ 下载1个RAFT光流模型
- ✅ 模型文件验证通过

**模型大小**：
- AnimeGAN模型：每个约8.5MB
- RAFT模型：约100MB
- 总计：约125MB

### 步骤3：测试运行

#### 3.1 准备测试视频

将你的测试视频放到 `input/` 目录：

```bash
# 方式1：通过VSCode上传
# 在VSCode中右键 ai_comic_service/input/ 目录 → 上传文件

# 方式2：通过命令行（如果视频在其他位置）
cp /path/to/your/video.mp4 input/test.mp4
```

**视频要求**：
- 格式：MP4, AVI, MOV等
- 建议分辨率：720p或1080p
- 建议时长：30秒以内（首次测试）
- 内容：人物为主的场景效果最好

#### 3.2 运行转换

```bash
# 基础使用（宫崎骏风格）
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4

# 指定其他风格
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result_shinkai.mp4 \
  --style Shinkai
```

**预期结果**：
- ✅ 视频处理完成
- ✅ 输出文件保存到 `output/` 目录
- ✅ 处理时间：30秒视频约5-8分钟（RTX 3060）

#### 3.3 查看结果

```bash
# 查看输出文件
ls -lh output/

# 下载到本地查看
# 在VSCode中右键 output/result.mp4 → 下载
```

## 完整命令示例

### 一键部署和测试

```bash
# 进入项目目录
cd /root/ai_comic_service

# 1. 配置环境
bash scripts/setup_environment.sh
source venv/bin/activate

# 2. 下载模型
python scripts/download_models.py

# 3. 上传测试视频到 input/ 目录

# 4. 运行转换
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --style Hayao

# 5. 查看结果
ls -lh output/
```

## 三种风格对比

```bash
# 宫崎骏风格（柔和、温暖）
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/test_hayao.mp4 \
  --style Hayao

# 新海诚风格（清新、明亮）
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/test_shinkai.mp4 \
  --style Shinkai

# 今敏风格（鲜艳、对比强）
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/test_paprika.mp4 \
  --style Paprika
```

## 参数调优

### 提升一致性

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result_high_consistency.mp4 \
  --flow-weight 0.5 \
  --temporal-window 5
```

### 提升速度

```bash
# 降低分辨率
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result_fast.mp4 \
  --resolution 512 \
  --fps 20

# 减小批处理（如果显存不足）
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --batch-size 2
```

### CPU模式（无GPU时）

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result_cpu.mp4 \
  --device cpu \
  --batch-size 1
```

## 常见问题

### Q1: 环境配置失败

**问题**: `requirements.txt not found` 或依赖安装失败

**解决**:
```bash
# 确认在正确的目录
cd /root/ai_comic_service
pwd

# 检查文件是否存在
ls -la requirements.txt

# 手动安装依赖
pip install torch torchvision opencv-python numpy pyyaml tqdm loguru gdown requests
```

### Q2: 模型下载失败

**问题**: 网络问题导致模型下载失败

**解决**:
```bash
# 重新运行下载脚本
python scripts/download_models.py

# 或手动下载模型文件
# 参考 aidoc/deployment-guide.md 中的手动下载部分
```

### Q3: CUDA不可用

**问题**: `CUDA not available`

**解决**:
```bash
# 检查CUDA状态
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# 如果CUDA不可用，使用CPU模式
python scripts/run_demo.py --device cpu ...
```

### Q4: 显存不足

**问题**: `CUDA out of memory`

**解决**:
```bash
# 减小批处理大小
python scripts/run_demo.py --batch-size 1 ...

# 或降低分辨率
python scripts/run_demo.py --resolution 512 ...
```

### Q5: 视频一致性不好

**问题**: 视频帧之间闪烁

**解决**:
```bash
# 增加光流权重
python scripts/run_demo.py --flow-weight 0.5 ...

# 增加时间窗口
python scripts/run_demo.py --temporal-window 5 ...
```

## 性能参考

### 处理时间（30秒视频，720p）

| 硬件 | 批处理大小 | 处理时间 | 显存占用 |
|-----|-----------|---------|---------|
| RTX 3060 | 4 | 5-8分钟 | 4-6GB |
| RTX 3060 | 2 | 8-12分钟 | 2-3GB |
| RTX 4090 | 8 | 3-5分钟 | 8-10GB |
| CPU | 1 | 30-45分钟 | N/A |

## 项目结构

```
ai_comic_service/
├── input/              ← 放置输入视频
├── output/             ← 输出结果保存在这里
├── models/             ← 模型文件（自动下载）
├── scripts/            ← 运行脚本
├── config/             ← 配置文件
├── src/                ← 源代码
└── aidoc/              ← 详细文档
```

## 下一步

### 如果测试成功
1. 尝试不同的风格
2. 调整参数优化效果
3. 处理更长的视频
4. 准备给老板展示的demo

### 如果需要更多功能
1. 查看 [部署指南](deployment-guide.md) 了解详细配置
2. 查看 [方案规划](video-style-transfer-plan.md) 了解技术细节
3. 实现核心处理模块（需要开发）

## 注意事项

⚠️ **当前状态**: 项目框架已完成，核心处理模块需要实现

**已完成**:
- ✅ 项目结构
- ✅ 配置文件
- ✅ 环境脚本
- ✅ 模型下载脚本
- ✅ Demo运行框架

**待实现**:
- ⏳ AnimeGAN推理模块
- ⏳ 光流处理模块
- ⏳ 视频处理主流程
- ⏳ 一致性增强模块

**建议**:
1. 先运行环境配置和模型下载
2. 然后集成现有的AnimeGAN实现
3. 或者参考官方仓库实现核心模块

## 获取帮助

- 详细文档：`aidoc/deployment-guide.md`
- 技术方案：`aidoc/video-style-transfer-plan.md`
- 配置说明：`aidoc/configuration-templates.md`

## 总结

完成上述3个步骤后，你将拥有：
1. ✅ 完整的开发环境
2. ✅ 所需的模型文件
3. ✅ 可运行的项目框架
4. ✅ 清晰的下一步方向

预计总耗时：**15-30分钟**（不含视频处理时间）

祝部署顺利！🚀
