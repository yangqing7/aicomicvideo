#!/usr/bin/env python3
"""
检查TensorFlow模型的输入输出张量名称
"""

import tensorflow as tf
import sys

if len(sys.argv) < 2:
    print("用法: python check_model.py <model_path>")
    sys.exit(1)

model_path = sys.argv[1]

# 加载模型
with tf.io.gfile.GFile(model_path, 'rb') as f:
    graph_def = tf.compat.v1.GraphDef()
    graph_def.ParseFromString(f.read())

# 导入图
with tf.Graph().as_default() as graph:
    tf.import_graph_def(graph_def, name='')
    
    # 列出所有操作
    print("模型中的所有操作:")
    print("="*60)
    
    ops = graph.get_operations()
    
    # 查找输入和输出操作
    input_ops = []
    output_ops = []
    
    for op in ops:
        # 打印前20个和后20个操作
        if len(input_ops) < 20 or len(ops) - len(input_ops) < 20:
            print(f"操作名称: {op.name}, 类型: {op.type}")
            if op.type == 'Placeholder':
                input_ops.append(op.name)
        
        # 查找可能的输出操作
        if 'output' in op.name.lower() or 'result' in op.name.lower():
            output_ops.append(op.name)
    
    print("\n" + "="*60)
    print("可能的输入张量 (Placeholder):")
    for name in input_ops:
        print(f"  - {name}:0")
    
    print("\n可能的输出张量:")
    for name in output_ops:
        print(f"  - {name}:0")
    
    print("\n" + "="*60)
    print(f"总操作数: {len(ops)}")
