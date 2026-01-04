# 视频风格转换项目规划方案

## 项目背景
- **目标**：实现实景视频转动漫卡通风格
- **挑战**：保持视频帧之间的一致性
- **需求**：快速demo展示，处理速度要合理

## 推荐方案对比

### 方案1：AnimeGANv3 + 光流一致性（推荐用于快速demo）
**优势**：
- 处理速度快，单帧推理时间约0.1-0.3秒
- 模型轻量，易于部署
- 效果稳定，适合demo展示

**一致性保障**：
- 使用光流算法（如RAFT）追踪帧间运动
- 对相邻帧进行特征对齐
- 后处理平滑过渡

**适用场景**：
- 快速原型验证
- 人物为主的场景
- 对艺术风格要求不极致的情况

### 方案2：EbSynth + 关键帧风格化
**优势**：
- 极佳的时间一致性
- 只需处理关键帧，其他帧通过传播生成
- 开源免费

**工作流程**：
1. 每隔N帧选择一个关键帧
2. 使用AnimeGAN等对关键帧进行风格化
3. EbSynth自动传播风格到中间帧

**适用场景**：
- 对一致性要求高
- 可以接受一定的处理时间
- 适合短视频demo

### 方案3：Stable Diffusion + ControlNet + Temporal Consistency
**优势**：
- 风格多样性强
- 可控性好
- 效果精美

**劣势**：
- 处理速度较慢
- 需要较强GPU支持
- 配置复杂

**不推荐原因**：demo时间紧，配置成本高

### 方案4：CoDeF（Content Deformation Fields）
**优势**：
- 2023年新方案，一致性极佳
- 基于隐式神经表示
- 可以结合各种风格化方法

**劣势**：
- 较新，可能存在兼容性问题
- 需要一定的调试时间

## 最终推荐：方案1 + 方案2混合

### 技术栈组合
```
AnimeGANv3（风格转换） + RAFT（光流） + EbSynth（可选增强）
```

### 为什么选择这个组合？
1. **速度快**：AnimeGANv3单帧处理快，适合demo
2. **一致性好**：光流算法保证基础一致性
3. **可扩展**：如果效果不够好，可以加入EbSynth增强
4. **易部署**：Python生态完善，依赖清晰

## 项目目录结构

```
/root/ai_comic_service/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖
├── aidoc/                       # 文档目录
│   └── video-style-transfer-plan.md
├── config/                      # 配置文件
│   ├── model_config.yaml       # 模型配置
│   └── processing_config.yaml  # 处理参数配置
├── models/                      # 模型文件目录
│   ├── animegan/               # AnimeGAN模型
│   ├── raft/                   # 光流模型
│   └── download_models.py      # 模型下载脚本
├── src/                        # 源代码
│   ├── __init__.py
│   ├── style_transfer.py       # 风格转换核心
│   ├── optical_flow.py         # 光流处理
│   ├── video_processor.py      # 视频处理主流程
│   ├── consistency.py          # 一致性增强
│   └── utils.py                # 工具函数
├── scripts/                    # 脚本文件
│   ├── setup.sh                # 环境设置脚本
│   └── run_demo.py             # demo运行脚本
├── input/                      # 输入视频目录
├── output/                     # 输出结果目录
├── temp/                       # 临时文件目录
└── notebooks/                  # Jupyter notebooks（可选）
    └── demo.ipynb              # 交互式demo
```

## 核心依赖

```python
# requirements.txt 主要内容
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pillow>=10.0.0
pyyaml>=6.0
tqdm>=4.65.0
# 可选：如果使用EbSynth
# ebsynth-python
```

## 实现流程图

```mermaid
graph TD
    A[输入视频] --> B[视频分帧]
    B --> C[帧预处理]
    C --> D[AnimeGAN风格转换]
    C --> E[RAFT光流计算]
    D --> F[一致性增强]
    E --> F
    F --> G[后处理平滑]
    G --> H[帧合成视频]
    H --> I[输出结果]
```

## 处理流程说明

### 阶段1：视频预处理
- 读取视频文件
- 提取所有帧
- 调整分辨率（建议720p，平衡质量和速度）
- 帧率处理（可降低到24fps）

### 阶段2：风格转换
- 使用AnimeGANv3对每帧进行风格化
- 批处理提升效率
- GPU加速

### 阶段3：一致性增强
- 计算相邻帧的光流
- 根据光流对齐特征
- 时间域平滑滤波
- 可选：关键帧+EbSynth传播

### 阶段4：后处理
- 颜色校正
- 边缘平滑
- 合成最终视频

## 性能预估

### 硬件要求
- **最低配置**：GTX 1660 Ti（6GB显存）
- **推荐配置**：RTX 3060（12GB显存）
- **理想配置**：RTX 4090（24GB显存）

### 处理速度参考
- 720p视频，30秒时长
- RTX 3060：约5-8分钟
- RTX 4090：约2-3分钟

## 文件上传方式

### 方式1：VSCode远程上传（推荐）
1. 在VSCode左侧资源管理器中
2. 右键点击 [`/root/ai_comic_service`](/root/ai_comic_service) 目录
3. 选择"上传文件"或"上传文件夹"
4. 选择本地项目文件

### 方式2：使用Git
```bash
# 在远程服务器上
cd /root/ai_comic_service
git clone <你的项目仓库地址>
```

### 方式3：使用scp命令
```bash
# 在本地电脑上执行
scp -r /path/to/local/project user@remote-server:/root/ai_comic_service/
```

### 方式4：使用rsync（大文件推荐）
```bash
# 在本地电脑上执行
rsync -avz --progress /path/to/local/project user@remote-server:/root/ai_comic_service/
```

## 快速开始步骤

### 步骤1：确认项目目录
项目主目录位于：[`/root/ai_comic_service`](/root/ai_comic_service)

### 步骤2：上传或创建文件
- 如果已有项目：上传到 [`/root/ai_comic_service/`](/root/ai_comic_service)
- 如果从零开始：在该目录下创建文件

### 步骤3：安装依赖
```bash
cd /root/ai_comic_service
pip install -r requirements.txt
```

### 步骤4：下载模型
```bash
python models/download_models.py
```

### 步骤5：运行demo
```bash
python scripts/run_demo.py --input input/test.mp4 --output output/result.mp4
```

## 优化建议

### 提升一致性的技巧
1. **降低帧率**：从30fps降到24fps，减少帧间差异
2. **关键帧策略**：每5-10帧设置一个关键帧
3. **时间窗口平滑**：使用3-5帧的滑动窗口平均
4. **特征对齐**：使用光流warp前一帧特征

### 提升速度的技巧
1. **批处理**：一次处理多帧
2. **分辨率控制**：先降分辨率处理，再超分
3. **模型量化**：使用INT8或FP16精度
4. **多GPU并行**：如果有多张显卡

## 替代方案（如果主方案不满意）

### 备选A：Rerender A Video
- 基于Stable Diffusion
- 一致性很好
- 但速度较慢

### 备选B：Video-P2P
- 基于扩散模型
- 可以做精细控制
- 需要较强GPU

### 备选C：Pix2Pix Video
- 经典方案
- 需要配对数据训练
- 一致性有保障

## 注意事项

1. **模型文件较大**：AnimeGAN模型约8-50MB，RAFT模型约100MB
2. **显存管理**：注意批处理大小，避免OOM
3. **版权问题**：确保使用的视频素材有授权
4. **效果调优**：可能需要调整参数才能达到最佳效果

## 下一步行动

1. 确认使用哪个方案
2. 创建项目目录结构
3. 准备测试视频素材
4. 配置开发环境
5. 实现核心功能
6. 测试和优化

## 预期交付物

- 可运行的Python项目
- 处理后的demo视频
- 简单的使用文档
- 参数配置说明
