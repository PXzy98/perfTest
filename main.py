#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Qwen3 local benchmark (Windows / WSL friendly) - no CLI args.

What it does:
- Loads a local Qwen3 model (local path or HF id already cached)
- Asks a complex question
- Records a performance matrix to a timestamped JSON file:
  load time, first-token latency, total generation time, tokens/s,
  prompt/generated token counts, RAM delta, and (if available) GPU peak memory.

Dependencies:
  pip install -U transformers torch psutil
Optional (for device_map="auto"):
  pip install -U accelerate safetensors
Optional (Windows AMD DirectML):
  pip install torch-directml
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

# ============================================================
# 1) CONFIG: set variables here (no CLI arguments)
# ============================================================

# ========== 修改这里的模型名字 ==========
# 常用模型 (标准 FP16/BF16 版本，兼容性好):
#   "Qwen/Qwen2.5-3B-Instruct"  - 3B 参数，约 6GB
#   "Qwen/Qwen2.5-7B-Instruct"  - 7B 参数，约 14GB
#   "Qwen/Qwen2.5-14B-Instruct" - 14B 参数，约 28GB
#   "Qwen/Qwen2.5-32B-Instruct" - 32B 参数，约 64GB
#
# 注意：避免使用 FP8 版本（需要 Triton，ROCm 不兼容）
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# =======================================

CONFIG = {
    # Model location: 使用上面的 MODEL_NAME 变量
    # 如需使用本地模型，改为: "./models/Qwen_Qwen3-4B"
    "MODEL_PATH": MODEL_NAME,

    # 在线下载模式，设为 False
    # 如使用本地模型，设为 True
    "LOCAL_FILES_ONLY": False,

    # Qwen models often work best with this True.
    "TRUST_REMOTE_CODE": True,

    # Device: "auto" | "cuda" | "cpu" | "dml" | "mps"
    # - WSL (NVIDIA or AMD ROCm): typically "cuda"
    # - Windows AMD DirectML: "dml" (optional)
    # - ROCm 不稳定时使用 "cpu" 避免死机
    "DEVICE": "cuda",

    # Dtype: "auto" | "bf16" | "fp16" | "fp32"
    # ROCm 建议使用 fp16 或 fp32，避免 bf16
    "DTYPE": "fp16",

    # ROCm 安全模式：启用额外的稳定性检查
    # 设为 False 允许在 GPU 上运行
    "ROCM_SAFE_MODE": False,

    # If model is large, you can enable device_map to spread layers (requires accelerate):
    # "" (empty) disables device_map and uses model.to(device)
    # "auto" enables device_map="auto"
    "DEVICE_MAP": "auto",

    # Generation params
    "MAX_NEW_TOKENS": 512,
    "TEMPERATURE": 0.2,
    "TOP_P": 0.9,
    "DO_SAMPLE": False,
    "SEED": 42,

    # Benchmark question (leave empty to use default complex question)
    "QUESTION": "",

    # Output directory; file name will include timestamp automatically.
    "OUT_DIR": "./bench_out",

    # How many chars of output preview to store in JSON
    "PREVIEW_CHARS": 800,
}

# ============================================================
# 2) Helpers
# ============================================================


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def now_stamp() -> str:
    # timestamp for filename
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_filename(s: str, max_len: int = 60) -> str:
    s = s.strip()
    s = re.sub(r"[^\w\-\.]+", "_", s)
    return s[:max_len].strip("_") or "model"


def env_summary() -> Dict[str, Any]:
    return {
        "timestamp": now_iso(),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": getattr(torch, "__version__", None),
    }


def get_process_memory_mb() -> float:
    p = psutil.Process(os.getpid())
    rss = p.memory_info().rss
    return rss / (1024**2)


def pick_device(device_arg: str) -> Tuple[str, Optional[torch.device]]:
    device_arg = (device_arg or "auto").lower()
    if device_arg not in ("auto", "cuda", "cpu", "dml", "mps"):
        raise ValueError(f"Unsupported DEVICE={device_arg}")

    # Check for ROCm
    is_rocm = False
    if torch.cuda.is_available():
        try:
            # ROCm 通常在 torch.version.hip 中有版本号
            if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                is_rocm = True
                print(f"[INFO] 检测到 ROCm 环境: {torch.version.hip}")
                if CONFIG.get("ROCM_SAFE_MODE", False):
                    print("[WARNING] ROCm 安全模式已启用（ROCM_SAFE_MODE=True）")
                    print("[WARNING] 如果遇到死机，请设置 CONFIG['DEVICE']='cpu'")
                else:
                    print("[INFO] ROCm 安全模式已禁用，将使用 GPU 加速")
        except Exception:
            pass


    # DirectML (Windows) optional
    if device_arg in ("auto", "dml"):
        if device_arg == "dml":
            try:
                import torch_directml  # type: ignore

                return "dml", torch_directml.device()
            except Exception as e:
                raise RuntimeError(
                    "DEVICE='dml' requested but torch-directml not available or failed. "
                    "Install: pip install torch-directml"
                ) from e

    # CUDA / ROCm(HIP) generally appear as torch.cuda.is_available()
    if device_arg in ("auto", "cuda"):
        if torch.cuda.is_available():
            if is_rocm:
                print("[WARNING] 使用 ROCm CUDA 模式，如果死机请设置 DEVICE='cpu'")
            return "cuda", torch.device("cuda")
        if device_arg == "cuda":
            raise RuntimeError("DEVICE='cuda' requested but torch.cuda.is_available() is False.")

    # Apple MPS (safe to include)
    if device_arg in ("auto", "mps"):
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", torch.device("mps")
        if device_arg == "mps":
            raise RuntimeError("DEVICE='mps' requested but MPS not available.")

    return "cpu", torch.device("cpu")


def cuda_device_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        info.update(
            {
                "cuda_device_index": idx,
                "cuda_device_name": torch.cuda.get_device_name(idx),
                "cuda_capability": torch.cuda.get_device_capability(idx),
            }
        )
    return info


def maybe_reset_peak_memory(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def maybe_get_peak_memory(device_type: str) -> Dict[str, Any]:
    if device_type == "cuda" and torch.cuda.is_available():
        out: Dict[str, Any] = {}
        try:
            out["gpu_max_memory_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024**2)
            out["gpu_max_memory_reserved_mb"] = torch.cuda.max_memory_reserved() / (1024**2)
        except Exception:
            pass
        return out
    return {}


def resolve_dtype(dtype_str: str, device_type: str) -> torch.dtype:
    dtype_str = (dtype_str or "auto").lower()
    if dtype_str not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError("DTYPE must be one of: auto|bf16|fp16|fp32")

    if dtype_str == "bf16":
        return torch.bfloat16
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "fp32":
        return torch.float32

    # auto
    # Check for ROCm - avoid bfloat16 on ROCm
    is_rocm = False
    if torch.cuda.is_available():
        try:
            if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                is_rocm = True
        except Exception:
            pass

    if is_rocm:
        print("[INFO] ROCm 检测到，使用 float16 而非 bfloat16")
        return torch.float16

    if device_type in ("cuda", "mps"):
        # If bf16 causes issues on your stack, set DTYPE="fp16"
        return torch.bfloat16
    return torch.float32


def build_default_complex_question() -> str:
    return (
        "你是一个资深系统架构师。假设我有一个边缘侧多摄像头事故检测系统："
        "每路视频 1080p@30fps，总共 8 路；边缘设备只有 1 张中端 GPU 和 16GB RAM。"
        "现在我要在保持检测准确率的前提下，把端到端告警延迟（从帧到告警）压到 300ms 以内，"
        "同时系统必须可解释（能给出触发告警的证据片段），并且要有降级方案（GPU 忙或不可用时也要尽量工作）。\n\n"
        "请你给出一个可落地的设计方案，至少包含：\n"
        "1) 关键模块划分（解码/采样/推理/跟踪/告警/证据生成/存储/可视化）以及模块之间的数据契约；\n"
        "2) 资源调度策略（batch、优先级、背压、丢帧策略），并解释为什么满足 300ms 延迟；\n"
        "3) 解释性与证据生成（如何保存前后文、如何做事件摘要、如何避免存储爆炸）；\n"
        "4) GPU 不可用或过载时的降级路径（包括精度/速度折中）；\n"
        "5) 给出一份风险清单（至少 8 条），每条风险附带监控指标与缓解措施。\n\n"
        "要求：用条目化结构输出，必要处用伪代码或公式辅助说明。"
    )


def apply_chat_template_if_possible(tokenizer, user_text: str) -> torch.Tensor:
    messages = [
        {"role": "system", "content": "You are a precise, practical assistant."},
        {"role": "user", "content": user_text},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
        except Exception:
            pass
    raw = f"System: You are a precise, practical assistant.\nUser: {user_text}\nAssistant:"
    return tokenizer(raw, return_tensors="pt")["input_ids"]


# ============================================================
# 3) Metrics structure
# ============================================================


@dataclass
class PerfMatrix:
    # Environment
    env: Dict[str, Any]
    device_type: str
    device_detail: Dict[str, Any]

    # Model / tokenizer
    model_path: str
    trust_remote_code: bool
    local_files_only: bool
    dtype: str
    device_map: str

    # Prompt / generation params
    prompt_tokens: int
    max_new_tokens: int
    temperature: float
    top_p: float
    do_sample: bool
    seed: int

    # Timing
    model_load_s: float
    tokenize_s: float
    first_token_latency_s: float
    generate_total_s: float

    # Throughput
    generated_tokens: int
    tokens_per_s: float

    # Memory
    ram_rss_start_mb: float
    ram_rss_end_mb: float
    ram_rss_delta_mb: float
    gpu_stats: Dict[str, Any]

    # Output samples
    output_text_preview: str


# ============================================================
# 4) Main benchmark
# ============================================================


def main() -> None:
    torch.manual_seed(int(CONFIG["SEED"]))

    env = env_summary()
    device_type, torch_device = pick_device(str(CONFIG["DEVICE"]))

    device_detail: Dict[str, Any] = {}
    if device_type == "cuda":
        device_detail.update(cuda_device_info())
    elif device_type == "dml":
        device_detail["directml"] = True
        device_detail["note"] = "DirectML op coverage varies; if errors occur, use CUDA/WSL/CPU."
    else:
        device_detail["torch_device"] = str(torch_device)

    dtype = resolve_dtype(str(CONFIG["DTYPE"]), device_type)

    # Output filename with timestamp
    out_dir = str(CONFIG["OUT_DIR"])
    os.makedirs(out_dir, exist_ok=True)

    model_id_for_name = sanitize_filename(str(CONFIG["MODEL_PATH"]).split("/")[-1])
    out_name = f"perf_{model_id_for_name}_{device_type}_{now_stamp()}.json"
    out_path = os.path.join(out_dir, out_name)

    # Memory start
    ram_start = get_process_memory_mb()

    # Load tokenizer + model
    t0 = time.perf_counter()

    # Normalize model path handling
    model_path_raw = str(CONFIG["MODEL_PATH"]).strip()

    # Convert to absolute path if it's a relative path
    if not os.path.isabs(model_path_raw):
        model_path = os.path.abspath(model_path_raw)
    else:
        model_path = model_path_raw

    # Check if it's a local directory
    is_local_path = os.path.isdir(model_path)

    if is_local_path:
        print(f"\n[INFO] 检测到本地模型目录: {model_path}")
    else:
        print(f"\n[INFO] 使用 Hugging Face 模型 ID: {model_path_raw}")
        model_path = model_path_raw  # Use original HF ID

    print(f"[INFO] is_local_path={is_local_path}, local_files_only={CONFIG['LOCAL_FILES_ONLY']}, trust_remote_code={CONFIG['TRUST_REMOTE_CODE']}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=bool(CONFIG["TRUST_REMOTE_CODE"]),
        local_files_only=bool(CONFIG["LOCAL_FILES_ONLY"]) if not is_local_path else True,
        use_fast=True,
    )
    print(f"[INFO] Tokenizer loaded in {time.perf_counter() - t0:.2f}s")

    model_kwargs = dict(
        trust_remote_code=bool(CONFIG["TRUST_REMOTE_CODE"]),
        local_files_only=bool(CONFIG["LOCAL_FILES_ONLY"]) if not is_local_path else True,
        dtype=dtype,
    )

    device_map = str(CONFIG["DEVICE_MAP"]).strip()

    print(f"\n[INFO] Loading model from {model_path}...")
    print(f"[INFO] dtype={str(dtype).replace('torch.', '')}, device_map={device_map or '(none)'}")

    t_model_start = time.perf_counter()
    if device_map:
        model_kwargs["device_map"] = device_map  # requires accelerate
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if torch_device is not None:
            print(f"[INFO] Moving model to {torch_device}...")
            model = model.to(torch_device)

    print(f"[INFO] Model loaded in {time.perf_counter() - t_model_start:.2f}s")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    model_load_s = time.perf_counter() - t0

    # Build question
    q = str(CONFIG["QUESTION"]).strip() or build_default_complex_question()

    # Tokenize
    t1 = time.perf_counter()
    input_ids = apply_chat_template_if_possible(tokenizer, q)
    tokenize_s = time.perf_counter() - t1

    prompt_tokens = int(input_ids.shape[-1])

    # Move input_ids to the correct device
    if device_map:
        # When using device_map, model is on GPU, so move input_ids to GPU
        if torch_device is not None and str(torch_device) != "cpu":
            input_for_generate = input_ids.to(torch_device)
        else:
            # Fallback: move to cuda:0 if available
            input_for_generate = input_ids.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        input_for_generate = input_ids.to(torch_device)

    gen_kwargs = dict(
        max_new_tokens=int(CONFIG["MAX_NEW_TOKENS"]),
        do_sample=bool(CONFIG["DO_SAMPLE"]),
        temperature=float(CONFIG["TEMPERATURE"]),
        top_p=float(CONFIG["TOP_P"]),
        use_cache=True,
    )

    maybe_reset_peak_memory(device_type)

    # Use streamer to measure first token latency
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_start = time.perf_counter()
    first_token_time: Optional[float] = None
    chunks = []

    def _generate():
        with torch.inference_mode():
            model.generate(input_for_generate, streamer=streamer, **gen_kwargs)

    th = threading.Thread(target=_generate, daemon=True)
    th.start()

    for text in streamer:
        if first_token_time is None and text:
            first_token_time = time.perf_counter()
        chunks.append(text)

    th.join()
    gen_end = time.perf_counter()

    output_text = "".join(chunks).strip()

    first_token_latency_s = (first_token_time - gen_start) if first_token_time else -1.0
    generate_total_s = gen_end - gen_start

    # Token count (re-tokenize output)
    try:
        gen_token_ids = tokenizer(output_text, return_tensors="pt")["input_ids"]
        generated_tokens = int(gen_token_ids.shape[-1])
    except Exception:
        generated_tokens = -1

    tokens_per_s = (generated_tokens / generate_total_s) if (generate_total_s > 0 and generated_tokens > 0) else -1.0

    # Memory end
    ram_end = get_process_memory_mb()
    gpu_stats = maybe_get_peak_memory(device_type)

    matrix = PerfMatrix(
        env=env,
        device_type=device_type,
        device_detail=device_detail,
        model_path=str(CONFIG["MODEL_PATH"]),
        trust_remote_code=bool(CONFIG["TRUST_REMOTE_CODE"]),
        local_files_only=bool(CONFIG["LOCAL_FILES_ONLY"]),
        dtype=str(dtype).replace("torch.", ""),
        device_map=device_map,
        prompt_tokens=prompt_tokens,
        max_new_tokens=int(CONFIG["MAX_NEW_TOKENS"]),
        temperature=float(CONFIG["TEMPERATURE"]),
        top_p=float(CONFIG["TOP_P"]),
        do_sample=bool(CONFIG["DO_SAMPLE"]),
        seed=int(CONFIG["SEED"]),
        model_load_s=float(model_load_s),
        tokenize_s=float(tokenize_s),
        first_token_latency_s=float(first_token_latency_s),
        generate_total_s=float(generate_total_s),
        generated_tokens=int(generated_tokens),
        tokens_per_s=float(tokens_per_s),
        ram_rss_start_mb=float(ram_start),
        ram_rss_end_mb=float(ram_end),
        ram_rss_delta_mb=float(ram_end - ram_start),
        gpu_stats=gpu_stats,
        output_text_preview=output_text[: int(CONFIG["PREVIEW_CHARS"])],
    )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(asdict(matrix), f, ensure_ascii=False, indent=2)

    # Console summary
    print("\n=== Qwen3 Benchmark Summary ===")
    print(f"Saved JSON: {out_path}")
    print(f"Model: {CONFIG['MODEL_PATH']}")
    print(f"Device: {device_type} | dtype={str(dtype).replace('torch.','')} | device_map={device_map or '(none)'}")
    if device_type == "cuda" and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    print(f"Prompt tokens: {prompt_tokens}")
    print(f"Generated tokens: {generated_tokens}")
    print(f"Load time (s): {model_load_s:.3f}")
    print(f"First token latency (s): {first_token_latency_s:.3f}")
    print(f"Generate total (s): {generate_total_s:.3f}")
    print(f"Throughput (tokens/s): {tokens_per_s:.3f}")
    print(f"RAM delta (MB): {(ram_end - ram_start):.1f}")
    if gpu_stats:
        for k, v in gpu_stats.items():
            try:
                print(f"{k}: {float(v):.1f}")
            except Exception:
                print(f"{k}: {v}")
    print("\n--- Output Preview ---")
    print(matrix.output_text_preview[:600])
    print("----------------------\n")


if __name__ == "__main__":
    main()
