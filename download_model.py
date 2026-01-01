#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
模型下载脚本 - 下载 Hugging Face 模型到本地 models 文件夹

使用方法:
  python download_model.py

这个脚本会下载 Qwen3-14B 模型到 ./models/ 文件夹，之后可以离线使用。
"""

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    print("[ERROR] 请先安装依赖: pip install transformers huggingface_hub")
    sys.exit(1)

# ============================================================
# 配置区域
# ============================================================

# 要下载的模型 ID
MODEL_ID = "Qwen/Qwen3-14B"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507-FP8"

# 本地保存目录
LOCAL_DIR = "./models"

# 是否使用镜像源（如果无法访问 huggingface.co）
# 设置为 True 使用 HF 镜像
USE_MIRROR = False
HF_ENDPOINT = "https://hf-mirror.com"  # 国内镜像

# ============================================================


def download_model():
    """下载模型和分词器到本地目录"""

    # 设置镜像（如果需要）
    if USE_MIRROR:
        os.environ["HF_ENDPOINT"] = HF_ENDPOINT
        print(f"[INFO] 使用镜像源: {HF_ENDPOINT}")

    # 创建本地目录
    os.makedirs(LOCAL_DIR, exist_ok=True)

    # 模型保存路径
    model_name_safe = MODEL_ID.replace("/", "_")
    save_path = os.path.join(LOCAL_DIR, model_name_safe)

    print(f"\n{'='*60}")
    print(f"下载模型: {MODEL_ID}")
    print(f"保存到: {os.path.abspath(save_path)}")
    print(f"{'='*60}\n")

    # 检查是否已存在
    if os.path.exists(save_path) and os.listdir(save_path):
        print(f"[WARNING] 目录 {save_path} 已存在且非空")
        response = input("是否重新下载? (y/N): ").strip().lower()
        if response != 'y':
            print("[INFO] 取消下载")
            return

    try:
        print("[INFO] 开始下载模型文件...")
        print("[INFO] 大模型下载可能需要较长时间，请耐心等待...")
        print(f"[INFO] 预计大小: ~28GB (Qwen3-14B)")

        # 使用 snapshot_download 下载整个仓库
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=save_path,
            local_dir_use_symlinks=False,
            resume_download=True,
            max_workers=4,
        )

        print(f"\n[SUCCESS] 模型下载完成!")
        print(f"[INFO] 模型位置: {os.path.abspath(save_path)}")
        print(f"\n[NEXT] 请修改 main.py 中的配置:")
        print(f"  CONFIG['MODEL_PATH'] = r\"{os.path.abspath(save_path)}\"")
        print(f"  CONFIG['LOCAL_FILES_ONLY'] = True")

        # 验证下载
        print("\n[INFO] 验证模型完整性...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                save_path,
                trust_remote_code=True,
                local_files_only=True
            )
            print("[SUCCESS] 分词器加载成功")

            # 不加载完整模型，只检查配置
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                save_path,
                trust_remote_code=True,
                local_files_only=True
            )
            print(f"[SUCCESS] 模型配置验证成功")
            print(f"[INFO] 模型架构: {config.model_type}")

        except Exception as e:
            print(f"[WARNING] 验证时出现问题: {e}")
            print("[INFO] 这可能是正常的，请尝试运行 main.py")

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断下载")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] 下载失败: {e}")
        print("\n可能的解决方案:")
        print("1. 检查网络连接")
        print("2. 如果无法访问 huggingface.co，设置 USE_MIRROR = True")
        print("3. 使用代理: export HTTP_PROXY=... 或 set HTTP_PROXY=...")
        print("4. 登录 HF: huggingface-cli login")
        sys.exit(1)


def list_downloaded_models():
    """列出已下载的模型"""
    if not os.path.exists(LOCAL_DIR):
        print(f"[INFO] 目录 {LOCAL_DIR} 不存在")
        return

    models = [d for d in os.listdir(LOCAL_DIR) if os.path.isdir(os.path.join(LOCAL_DIR, d))]

    if not models:
        print(f"[INFO] {LOCAL_DIR} 中没有已下载的模型")
    else:
        print(f"\n已下载的模型:")
        for model in models:
            path = os.path.join(LOCAL_DIR, model)
            size = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
            size_gb = size / (1024**3)
            print(f"  - {model} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="下载 Hugging Face 模型到本地")
    parser.add_argument("--list", action="store_true", help="列出已下载的模型")
    parser.add_argument("--model", type=str, help="指定要下载的模型 ID (默认: Qwen/Qwen3-14B)")
    parser.add_argument("--mirror", action="store_true", help="使用 HF 镜像源")

    args = parser.parse_args()

    if args.list:
        list_downloaded_models()
    else:
        if args.model:
            MODEL_ID = args.model
        if args.mirror:
            USE_MIRROR = True

        download_model()

