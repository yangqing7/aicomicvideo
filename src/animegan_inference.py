"""
AnimeGAN推理模块
使用AnimeGANv3模型进行图像风格转换
"""

import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Optional, Union
from loguru import logger


class AnimeGANInference:
    """AnimeGAN推理类"""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        初始化AnimeGAN推理器
        
        Args:
            model_path: 模型文件路径 (.pb格式)
            device: 设备 ('cpu' 或 'cuda')
        """
        self.model_path = Path(model_path)
        self.device = device
        self.model = None
        
        # 配置TensorFlow
        self._configure_tensorflow()
        
        # 加载模型
        self._load_model()
        
    def _configure_tensorflow(self):
        """配置TensorFlow"""
        # 设置日志级别
        tf.get_logger().setLevel('ERROR')
        
        # 配置GPU（如果可用）
        if self.device == 'cuda':
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                try:
                    # 设置GPU内存增长
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    logger.info(f"TensorFlow使用GPU: {len(gpus)}个设备")
                except RuntimeError as e:
                    logger.warning(f"GPU配置失败: {e}")
                    logger.info("将使用CPU")
            else:
                logger.info("未检测到GPU，使用CPU")
        else:
            # 禁用GPU
            tf.config.set_visible_devices([], 'GPU')
            logger.info("TensorFlow使用CPU")
    
    def _load_model(self):
        """加载模型"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        logger.info(f"加载AnimeGAN模型: {self.model_path}")
        
        try:
            # 加载frozen graph
            with tf.io.gfile.GFile(str(self.model_path), 'rb') as f:
                graph_def = tf.compat.v1.GraphDef()
                graph_def.ParseFromString(f.read())
            
            # 导入图
            with tf.Graph().as_default() as graph:
                tf.import_graph_def(graph_def, name='')
                
                # 获取输入输出张量
                # AnimeGANv3模型的张量名称
                self.input_tensor = graph.get_tensor_by_name('AnimeGANv3_input:0')
                self.output_tensor = graph.get_tensor_by_name('generator_1/main/out_layer:0')
                
                # 创建会话
                config = tf.compat.v1.ConfigProto()
                config.gpu_options.allow_growth = True
                self.sess = tf.compat.v1.Session(graph=graph, config=config)
            
            logger.success("模型加载成功")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理图像
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            预处理后的图像
        """
        # BGR转RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 归一化到[-1, 1]
        image = image.astype(np.float32) / 127.5 - 1.0
        
        # 添加batch维度
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def postprocess(self, image: np.ndarray) -> np.ndarray:
        """
        后处理图像
        
        Args:
            image: 模型输出图像
            
        Returns:
            后处理后的图像 (BGR格式)
        """
        # 移除batch维度
        image = np.squeeze(image, axis=0)
        
        # 反归一化到[0, 255]
        image = (image + 1.0) * 127.5
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        # RGB转BGR
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        return image
    
    def inference(self, image: np.ndarray) -> np.ndarray:
        """
        对单张图像进行推理
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            风格转换后的图像 (BGR格式)
        """
        # 预处理
        input_image = self.preprocess(image)
        
        # 推理
        output_image = self.sess.run(
            self.output_tensor,
            feed_dict={self.input_tensor: input_image}
        )
        
        # 后处理
        result = self.postprocess(output_image)
        
        return result
    
    def inference_batch(self, images: list) -> list:
        """
        批量推理
        
        Args:
            images: 图像列表
            
        Returns:
            风格转换后的图像列表
        """
        results = []
        
        for image in images:
            result = self.inference(image)
            results.append(result)
        
        return results
    
    def __del__(self):
        """析构函数，关闭会话"""
        if hasattr(self, 'sess') and self.sess is not None:
            self.sess.close()


class AnimeGANInferencePyTorch:
    """
    AnimeGAN推理类（PyTorch版本）
    注意：这是一个占位实现，因为我们使用的是TensorFlow模型
    如果需要PyTorch版本，需要转换模型或使用PyTorch实现
    """
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        初始化AnimeGAN推理器
        
        Args:
            model_path: 模型文件路径
            device: 设备 ('cpu' 或 'cuda')
        """
        raise NotImplementedError(
            "当前使用的是TensorFlow模型(.pb格式)。"
            "如需使用PyTorch，请使用AnimeGANInference类或转换模型为.pth格式。"
        )


def load_animegan_model(model_path: str, device: str = 'cpu') -> AnimeGANInference:
    """
    加载AnimeGAN模型的便捷函数
    
    Args:
        model_path: 模型路径
        device: 设备
        
    Returns:
        AnimeGAN推理器
    """
    model_path = Path(model_path)
    
    if model_path.suffix == '.pb':
        # TensorFlow模型
        return AnimeGANInference(str(model_path), device)
    elif model_path.suffix == '.pth':
        # PyTorch模型
        raise NotImplementedError("PyTorch模型暂不支持，请使用.pb格式的TensorFlow模型")
    else:
        raise ValueError(f"不支持的模型格式: {model_path.suffix}")


def test_animegan_inference(model_path: str, test_image_path: str, 
                           output_path: str, device: str = 'cpu'):
    """
    测试AnimeGAN推理
    
    Args:
        model_path: 模型路径
        test_image_path: 测试图像路径
        output_path: 输出路径
        device: 设备
    """
    logger.info("开始测试AnimeGAN推理...")
    
    # 加载模型
    model = load_animegan_model(model_path, device)
    
    # 读取测试图像
    image = cv2.imread(test_image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {test_image_path}")
    
    logger.info(f"输入图像大小: {image.shape}")
    
    # 推理
    import time
    start_time = time.time()
    result = model.inference(image)
    inference_time = time.time() - start_time
    
    logger.info(f"推理时间: {inference_time:.3f}秒")
    logger.info(f"输出图像大小: {result.shape}")
    
    # 保存结果
    cv2.imwrite(output_path, result)
    logger.success(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    # 测试代码
    import sys
    
    if len(sys.argv) < 4:
        print("用法: python animegan_inference.py <model_path> <input_image> <output_image>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    input_image = sys.argv[2]
    output_image = sys.argv[3]
    
    test_animegan_inference(model_path, input_image, output_image)
