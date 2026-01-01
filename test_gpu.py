#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试 GPU 可用性
"""

import torch

print("=" * 60)
print("PyTorch GPU 检测")
print("=" * 60)

print(f"\nPyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU: {torch.cuda.current_device()}")
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    # 检测 ROCm
    if hasattr(torch.version, 'hip') and torch.version.hip:
        print(f"ROCm 版本: {torch.version.hip}")
        print("这是 AMD GPU (ROCm)")
    else:
        print("这是 NVIDIA GPU (CUDA)")

    # 测试简单计算
    print("\n测试 GPU 计算...")
    try:
        x = torch.randn(1000, 1000, device='cuda')
        y = torch.randn(1000, 1000, device='cuda')
        z = torch.mm(x, y)
        print(f"✓ GPU 计算测试成功! 结果形状: {z.shape}")
    except Exception as e:
        print(f"✗ GPU 计算测试失败: {e}")
else:
    print("\n[警告] CUDA 不可用，只能使用 CPU 模式")
    print("可能的原因:")
    print("1. 没有安装支持 CUDA 的 PyTorch")
    print("2. 显卡驱动未正确安装")
    print("3. 显卡不支持 CUDA")

print("\n" + "=" * 60)

