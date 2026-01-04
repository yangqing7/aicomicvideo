# 核心模块实现总结

## 已完成的模块

### 1. src/utils.py - 工具函数模块
**功能**：
- 视频信息加载和读写
- 帧大小调整和归一化
- 图像与张量转换
- PSNR计算和帧混合
- 时间格式化等辅助函数

**主要函数**：
- `load_video_info()` - 加载视频信息
- `read_video_frames()` - 读取视频帧
- `write_video_frames()` - 写入视频帧
- `resize_frame()` - 调整帧大小
- `normalize_frame()` / `denormalize_frame()` - 帧归一化
- `frame_to_tensor()` / `tensor_to_frame()` - 帧张量转换
- `create_video_writer()` - 创建视频写入器
- `get_device()` - 获取PyTorch设备

### 2. src/animegan_inference.py - AnimeGAN推理模块
**功能**：
- 加载AnimeGANv3模型（TensorFlow .pb格式）
- 图像预处理和后处理
- 单张图像和批量图像推理

**主要类**：
- `AnimeGANInference` - AnimeGAN推理器（TensorFlow版本）
  - `preprocess()` - 预处理图像（BGR→RGB，归一化到[-1,1]）
  - `postprocess()` - 后处理图像（反归一化，RGB→BGR）
  - `inference()` - 单张图像推理
  - `inference_batch()` - 批量推理

**辅助函数**：
- `load_animegan_model()` - 加载模型的便捷函数
- `test_animegan_inference()` - 测试推理功能

### 3. src/optical_flow.py - 光流处理模块
**功能**：
- 使用RAFT或OpenCV计算光流
- 光流扭曲和可视化

**主要类**：
- `RAFTOpticalFlow` - RAFT光流计算器（支持回退到OpenCV）
  - `compute_flow_raft()` - 使用RAFT计算光流
  - `compute_flow_opencv()` - 使用OpenCV Farneback算法
  - `compute_flow()` - 自动选择方法
  - `warp_frame()` - 使用光流扭曲帧
  - `visualize_flow()` - 可视化光流

- `SimpleOpticalFlow` - 简单光流计算器（仅OpenCV）
  - `compute_flow()` - 计算光流
  - `warp_frame()` - 扭曲帧
  - `visualize_flow()` - 可视化

**辅助函数**：
- `load_optical_flow_model()` - 加载光流模型

### 4. src/consistency_enhancer.py - 一致性增强模块
**功能**：
- 使用光流增强帧间一致性
- 时间窗口平滑
- 自适应和遮挡感知增强

**主要类**：
- `ConsistencyEnhancer` - 基础一致性增强器
  - `enhance_with_flow()` - 使用光流增强
  - `enhance_with_temporal_window()` - 时间窗口平滑
  - `enhance_frame()` - 综合增强

- `AdaptiveConsistencyEnhancer` - 自适应增强器
  - 根据运动幅度自适应调整权重
  - 运动越大，权重越小（避免运动模糊）

- `OcclusionAwareEnhancer` - 遮挡感知增强器
  - 检测遮挡区域
  - 在非遮挡区域应用光流增强

**辅助函数**：
- `create_consistency_enhancer()` - 创建增强器的工厂函数

### 5. src/video_processor.py - 视频处理主流程
**功能**：
- 整合所有模块完成视频风格转换
- 支持进度显示和回调
- 批量视频处理

**主要类**：
- `VideoProcessor` - 视频处理器
  - `process_video()` - 处理单个视频
    - 加载视频信息
    - 逐帧处理：AnimeGAN风格转换 → 光流计算 → 一致性增强
    - 写入输出视频
    - 显示进度和统计信息

- `BatchVideoProcessor` - 批量视频处理器
  - `process_videos()` - 批量处理多个视频

**辅助函数**：
- `process_single_video()` - 处理单个视频的便捷函数

## 处理流程

```
输入视频
    ↓
读取帧
    ↓
调整大小（可选）
    ↓
AnimeGAN风格转换
    ↓
计算光流（当前帧 ← 前一帧）
    ↓
一致性增强
  - 使用光流扭曲前一帧
  - 混合当前帧和扭曲的前一帧
  - 时间窗口平滑
    ↓
写入输出视频
    ↓
输出视频
```

## 参数说明

### 视频处理参数
- `target_fps`: 目标帧率（None=保持原帧率）
- `target_resolution`: 目标分辨率高度（None=保持原分辨率）
- `enable_flow`: 是否启用光流一致性
- `flow_weight`: 光流权重（0-1），控制前一帧的影响
- `temporal_window`: 时间窗口大小（用于多帧平滑）
- `enhancer_type`: 增强器类型（'basic', 'adaptive', 'occlusion_aware'）

### 推荐配置

**高质量模式**（慢但效果好）：
```python
enable_flow=True
flow_weight=0.5
temporal_window=5
enhancer_type='adaptive'
```

**平衡模式**（默认）：
```python
enable_flow=True
flow_weight=0.3
temporal_window=3
enhancer_type='basic'
```

**快速模式**（快但一致性较差）：
```python
enable_flow=False
flow_weight=0.0
temporal_window=1
```

## 依赖项

### Python包
- `tensorflow` - AnimeGAN模型推理
- `opencv-python` - 视频处理和光流计算
- `numpy` - 数值计算
- `torch` - PyTorch（用于RAFT，可选）
- `tqdm` - 进度条
- `loguru` - 日志

### 模型文件
- `models/animegan/AnimeGANv3_Hayao_36.pb` - 宫崎骏风格
- `models/animegan/AnimeGANv3_Shinkai_37.pb` - 新海诚风格
- `models/raft/raft-things.pth` - RAFT光流模型（可选）

## 使用示例

### 基础使用
```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --style Hayao
```

### 高质量转换
```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --style Shinkai \
  --flow-weight 0.5 \
  --temporal-window 5
```

### CPU模式
```bash
python scripts/run_demo.py \
  --input input/test.mp4 \
  --output output/result.mp4 \
  --device cpu \
  --batch-size 1
```

## 性能优化建议

1. **使用GPU**：如果有CUDA支持，使用`--device cuda`可大幅提升速度
2. **降低分辨率**：使用`--resolution 512`可加快处理速度
3. **减少帧率**：使用`--fps 20`可减少处理帧数
4. **禁用光流**：使用`--no-flow`可提升速度但降低一致性
5. **减小时间窗口**：使用`--temporal-window 1`可减少内存占用

## 已知限制

1. **TensorFlow模型**：当前使用TensorFlow .pb格式，需要安装TensorFlow
2. **RAFT模型**：完整的RAFT实现需要额外的核心模块，当前回退到OpenCV光流
3. **批处理**：当前版本不支持真正的批处理，每次处理一帧
4. **内存占用**：处理高分辨率视频可能需要大量内存

## 下一步改进方向

1. 实现完整的RAFT模型支持
2. 支持真正的批处理以提升速度
3. 添加更多风格模型
4. 实现实时预览功能
5. 优化内存使用
6. 添加更多后处理效果
