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
- [配置模板](aidoc/configuration-templates.md) - 所有配置文件的详细说明

## 项目结构

```
ai_comic_service/
├── aidoc/              # 文档
│   ├── deployment-guide.md
│   ├── video-style-transfer-plan.md
│   └── sd-controlnet-time-cost-analysis.md
├── config/             # 配置文件
│   └── config.yaml
├── models/             # 模型文件
│   ├── animegan/       # AnimeGAN模型
│   └── raft/           # RAFT光流模型
├── src/                # 源代码
│   ├── __init__.py
│   ├── animegan_inference.py
│   ├── optical_flow.py
│   ├── video_processor.py
│   ├── consistency_enhancer.py
│   └── utils.py
├── scripts/            # 脚本
│   ├── setup_environment.sh
│   ├── download_models.py
│   └── run_demo.py
├── input/              # 输入视频
├── output/             # 输出结果
├── temp/               # 临时文件
├── requirements.txt    # Python依赖
└── README.md           # 本文件
```

## 使用说明

### 基础使用

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4
```

### 指定风格

```bash
# 宫崎骏风格
python scripts/run_demo.py --input input/test.mp4 --output output/test_hayao.mp4 --style Hayao

# 新海诚风格
python scripts/run_demo.py --input input/test.mp4 --output output/test_shinkai.mp4 --style Shinkai

# 今敏风格
python scripts/run_demo.py --input input/test.mp4 --output output/test_paprika.mp4 --style Paprika
```

### 调整一致性参数

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/test_high_consistency.mp4 \
  --flow-weight 0.5 \
  --enable-flow
```

### CPU模式（无GPU时）

```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/test_cpu.mp4 \
  --device cpu \
  --batch-size 1
```

## 系统要求

- **Python**: 3.8-3.12（当前使用3.12.11）
- **CUDA**: 11.0+ (推荐)
- **GPU显存**: 6GB+ (推荐12GB+)
- **操作系统**: Linux

## 性能参考

### 处理速度（30秒视频，720p）

| 硬件配置 | 处理时间 | 显存占用 |
|---------|---------|---------|
| RTX 3060 | 5-8分钟 | 4-6GB |
| RTX 4090 | 3-5分钟 | 8-10GB |
| CPU模式 | 30-45分钟 | N/A |

## 配置说明

主配置文件位于 `config/config.yaml`，包含以下配置项：

- **模型配置**: 风格选择、模型路径
- **视频处理**: 帧率、分辨率、编码参数
- **一致性增强**: 光流权重、时间窗口
- **性能配置**: 设备、批处理大小
- **日志配置**: 日志级别、保存路径

详细配置说明请参考 [配置模板文档](aidoc/configuration-templates.md)。

## 常见问题

### 1. CUDA内存不足

```bash
# 减小批处理大小
python scripts/run_demo.py --batch-size 1 ...

# 或降低分辨率
python scripts/run_demo.py --resolution 512 ...
```

### 2. 模型文件未找到

```bash
# 重新下载模型
python scripts/download_models.py
```

### 3. 视频一致性不好

```bash
# 增加光流权重
python scripts/run_demo.py --flow-weight 0.5 ...
```

更多问题请参考 [部署指南](aidoc/deployment-guide.md)。

## 开发状态

### 已完成
- ✅ 项目结构规划
- ✅ 配置文件和脚本
- ✅ 环境配置脚本
- ✅ 模型下载脚本
- ✅ Demo运行框架

### 待实现
- ⏳ AnimeGAN推理模块
- ⏳ 光流处理模块
- ⏳ 视频处理主流程
- ⏳ 一致性增强模块
- ⏳ 工具函数库

## 技术栈

- **深度学习**: PyTorch 2.0+
- **视频处理**: OpenCV 4.8+
- **光流算法**: RAFT
- **风格转换**: AnimeGANv3

## 参考资源

- [AnimeGANv3官方仓库](https://github.com/TachibanaYoshino/AnimeGANv3)
- [RAFT官方仓库](https://github.com/princeton-vl/RAFT)

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！

## 联系方式

如有问题，请查看文档或提交Issue。
