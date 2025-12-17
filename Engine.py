# engine.py
# -*- coding: utf-8 -*-
import time
from typing import Dict, Any, List, Tuple, Optional

import torch

from LLM_Transformer import MiniGPT, GPTConfig
from Analyze import profile_kv_prefill, profile_kv_decode_step, profile_no_cache_decode


def percentile(sorted_vals: List[float], q: float) -> float:
    """ q in [0, 100]
        作用：计算一个已排序列表的百分位数（如 P50、P90、P99）。
        用途：用于分析 decode 步骤耗时的分布（避免平均值掩盖长尾延迟）    
    """
    if not sorted_vals:
        return float("nan")
    if q <= 0:
        return sorted_vals[0]
    if q >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (q / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _cuda_event_time_ms(fn, device: torch.device) -> float:
    """ Time a callable using CUDA events (ms).
        作用：在 CUDA 上精确测量一个函数 fn() 的执行时间（毫秒）。
        原理：使用 torch.cuda.Event 记录开始/结束事件，并同步 GPU。
    """
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    starter.record()
    fn()
    ender.record()
    torch.cuda.synchronize(device)
    return float(starter.elapsed_time(ender))


def _cpu_time_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0

# 核心推理函数
# 模拟不使用 KV Cache 的朴素自回归生成
def no_cache_decode(
    model: MiniGPT,
    prompt_ids: torch.Tensor,  # (B, T)
    gen_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Baseline decode: every step recomputes the full history.
    This is intentionally slow for long sequences.
    """
    model.eval()
    B, T = prompt_ids.shape

    # We'll build a growing token buffer: (B, T + gen_len)
    tokens = torch.empty((B, T + gen_len), dtype=torch.long, device=device)
    tokens[:, :T] = prompt_ids

    prefill_ms = 0.0
    decode_step_ms: List[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    # Prefill (for baseline, just one full forward on prompt)
    def _prefill():
        logits, _ = model(tokens[:, :T], past_key_values=None, use_cache=False)
        return logits[:, -1, :]

    if device.type == "cuda":
        prefill_ms = _cuda_event_time_ms(_prefill, device)
    else:
        prefill_ms = _cpu_time_ms(_prefill)

    # Decode loop: each step runs model on tokens[:, :t] again
    next_logits = _prefill()
    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)  # (B,1)

    for step in range(gen_len):
        # write token
        tokens[:, T + step:T + step + 1] = next_token

        t_cur = T + step + 1

        def _step():
            logits, _ = model(tokens[:, :t_cur], past_key_values=None, use_cache=False)
            return logits[:, -1, :]

        if device.type == "cuda":
            ms = _cuda_event_time_ms(_step, device)
        else:
            ms = _cpu_time_ms(_step)

        decode_step_ms.append(ms)
        next_logits = _step()
        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

    peak_mem_mb = 0.0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    decode_sorted = sorted(decode_step_ms)
    decode_total_ms = sum(decode_step_ms)
    tokens_s = (B * gen_len) / (decode_total_ms / 1000.0 + 1e-12)

    return {
        "mode": "no_cache_decode",
        "batch_size": B,
        "prompt_len": T,
        "gen_len": gen_len,
        "prefill_ms": prefill_ms,
        "decode_avg_ms_per_token": decode_total_ms / max(gen_len, 1),
        "decode_p50_ms": percentile(decode_sorted, 50),
        "decode_p90_ms": percentile(decode_sorted, 90),
        "decode_p99_ms": percentile(decode_sorted, 99),
        "decode_tokens_per_second": tokens_s,
        "peak_gpu_mem_mb": peak_mem_mb,
        "decode_step_ms_list": decode_step_ms,
    }


def kv_cache_decode(
    model: MiniGPT,
    prompt_ids: torch.Tensor,  # (B, T)
    gen_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    KV-cache decode: prefill builds cache once; decode_step reuses it.
    """
    model.eval()
    B, T = prompt_ids.shape

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    # Prefill: build cache + last logits
    cache = None
    prefill_ms = 0.0

    def _prefill():
        nonlocal cache
        last_logits, cache = model.prefill(prompt_ids)  # cache is KVCache
        return last_logits

    if device.type == "cuda":
        prefill_ms = _cuda_event_time_ms(_prefill, device)
    else:
        prefill_ms = _cpu_time_ms(_prefill)

    last_logits = _prefill()
    next_token = torch.argmax(last_logits, dim=-1, keepdim=True)  # (B,1)

    decode_step_ms: List[float] = []

    for _ in range(gen_len):
        def _step():
            nonlocal cache
            step_logits, cache = model.decode_step(next_token, cache)
            return step_logits

        if device.type == "cuda":
            ms = _cuda_event_time_ms(_step, device)
        else:
            ms = _cpu_time_ms(_step)

        decode_step_ms.append(ms)
        step_logits = _step()
        next_token = torch.argmax(step_logits, dim=-1, keepdim=True)

    peak_mem_mb = 0.0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    decode_sorted = sorted(decode_step_ms)
    decode_total_ms = sum(decode_step_ms)
    tokens_s = (B * gen_len) / (decode_total_ms / 1000.0 + 1e-12)

    return {
        "mode": "kv_cache_decode",
        "batch_size": B,
        "prompt_len": T,
        "gen_len": gen_len,
        "prefill_ms": prefill_ms,
        "decode_avg_ms_per_token": decode_total_ms / max(gen_len, 1),
        "decode_p50_ms": percentile(decode_sorted, 50),
        "decode_p90_ms": percentile(decode_sorted, 90),
        "decode_p99_ms": percentile(decode_sorted, 99),
        "decode_tokens_per_second": tokens_s,
        "peak_gpu_mem_mb": peak_mem_mb,
        "decode_step_ms_list": decode_step_ms,
    }


def print_report(r: Dict[str, Any]):
    print(f"\n========== {r['mode']} ==========")
    print(f"Batch size:      {r['batch_size']}")
    print(f"Prompt length:   {r['prompt_len']}")
    print(f"Generate length: {r['gen_len']}")
    print(f"Prefill:         {r['prefill_ms']:.4f} ms  ({r['prefill_ms']/max(r['prompt_len'],1):.4f} ms/token)")
    print(f"Decode avg:      {r['decode_avg_ms_per_token']:.4f} ms/token")
    print(f"Decode P50/P90/P99: {r['decode_p50_ms']:.4f} / {r['decode_p90_ms']:.4f} / {r['decode_p99_ms']:.4f} ms")
    print(f"Decode throughput:  {r['decode_tokens_per_second']:.2f} tokens/s")
    if "peak_gpu_mem_mb" in r:
        print(f"Peak GPU memory: {r['peak_gpu_mem_mb']:.2f} MB")


if __name__ == "__main__":
    # 你可以在这里自由改配置喵 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(114514)

    cfg = GPTConfig(
        vocab_size=8192,
        max_seq_len=2048,
        n_layers=4,
        n_heads=4,
        d_model=256,
        mlp_hidden=1024,
        dropout=0.0,       # benchmark 建议关掉 dropout
        tie_weights=True,
    )
    model = MiniGPT(cfg).to(device).eval()

    # Benchmark settings
    B = 8
    prompt_len = 128
    gen_len = 128

    prompt_ids = torch.randint(0, cfg.vocab_size, (B, prompt_len), device=device)

    # 为了减少首次初始化对 P99 的污染，先做一次“热身”
    with torch.inference_mode():
        _ = model.prefill(prompt_ids)

    with torch.inference_mode():
        r_no = no_cache_decode(model, prompt_ids, gen_len=gen_len, device=device)
        r_kv = kv_cache_decode(model, prompt_ids, gen_len=gen_len, device=device)

    print_report(r_no)
    print_report(r_kv)

    # 直接给一个“结论提示”
    speedup = r_no["decode_avg_ms_per_token"] / max(r_kv["decode_avg_ms_per_token"], 1e-12)
    print("\n========== Summary (柚子提示) ==========")
    print(f"Decode avg speedup (no_cache / kv_cache): {speedup:.2f}x")
    if device.type == "cuda":
        print("通常你会看到：kv_cache 的 decode 更稳定、ms/token 更低，但 peak mem 更高喵。")

    # 1) profile prefill（建议先看它）
    profile_kv_prefill(
        model=model,
        prompt_ids=prompt_ids,
        out_dir="/home/ubuntu/wmy/Omelette_Workshop/Project_2_Result",
        tag=f"kv_prefill_B{B}_T{prompt_len}",
        warmup=2,
        active=8,
    )

    # 2) profile decode_step（最关键，建议必做）
    profile_kv_decode_step(
        model=model,
        prompt_ids=prompt_ids,
        gen_steps=64,
        out_dir="/home/ubuntu/wmy/Omelette_Workshop/Project_2_Result",
        tag=f"kv_decode_B{B}_T{prompt_len}_G64",
        warmup=2,
        active=20,
    )