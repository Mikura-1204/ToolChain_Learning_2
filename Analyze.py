# Analyze.py
# -*- coding: utf-8 -*-
import os
from typing import Dict, Any, Optional

import torch

from LLM_Transformer import MiniGPT


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _print_top_ops(prof: torch.profiler.profile, device: torch.device, topk: int = 15):
    print("\n[Profiler] Top Ops:")
    try:
        if device.type == "cuda":
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=topk))
        else:
            print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=topk))
    except Exception as e:
        print(f"(Failed to print table) {e}")


@torch.no_grad()
def profile_kv_prefill(
    model: MiniGPT,
    prompt_ids: torch.Tensor,                 # (B, T)
    out_dir: str = "/home/ubuntu/wmy/Omelette_Workshop/Project_2_Result",
    tag: str = "kv_prefill",
    warmup: int = 2,
    active: int = 8,
) -> Dict[str, Any]:
    """
    Profile: KV prefill (build cache once).
    Generates TensorBoard trace.
    """
    ensure_dir(out_dir)
    device = prompt_ids.device
    model.eval()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_dir = os.path.join(out_dir, tag)
    ensure_dir(trace_dir)

    schedule = torch.profiler.schedule(wait=0, warmup=warmup, active=active, repeat=1)

    with torch.inference_mode():
        with torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            # prefill repeated to collect enough steps
            for _ in range(warmup + active):
                _ = model.prefill(prompt_ids)  # returns (last_logits, cache)
                prof.step()

    _print_top_ops(prof, device)
    print(f"\n[Profiler] Trace saved to: {trace_dir}")
    print("打开方式喵：tensorboard --logdir ./profiler_traces")
    return {"trace_dir": trace_dir, "tag": tag}


@torch.no_grad()
def profile_kv_decode_step(
    model: MiniGPT,
    prompt_ids: torch.Tensor,                 # (B, T)
    gen_steps: int = 32,
    out_dir: str = "/home/ubuntu/wmy/Omelette_Workshop/Project_2_Result",
    tag: str = "kv_decode_step",
    warmup: int = 2,
    active: int = 20,
) -> Dict[str, Any]:
    """
    Profile: KV-cache decode step loop.
    Focuses on decode_step performance (most important in LLM serving).
    """
    ensure_dir(out_dir)
    device = prompt_ids.device
    model.eval()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_dir = os.path.join(out_dir, tag)
    ensure_dir(trace_dir)

    schedule = torch.profiler.schedule(wait=0, warmup=warmup, active=active, repeat=1)

    with torch.inference_mode():
        # build cache once (not profiled yet)
        _, cache = model.prefill(prompt_ids)
        next_token = torch.randint(0, model.cfg.vocab_size, (prompt_ids.size(0), 1), device=device)

        with torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            # Run a bit longer than active steps; profiler will decide which steps to record
            total_steps = max(gen_steps, warmup + active)
            for _ in range(total_steps):
                _logits, cache = model.decode_step(next_token, cache)
                # next token can be argmax or random; for perf, random is fine
                next_token = torch.randint(0, model.cfg.vocab_size, (prompt_ids.size(0), 1), device=device)
                prof.step()

    _print_top_ops(prof, device)
    print(f"\n[Profiler] Trace saved to: {trace_dir}")
    print("打开方式喵：tensorboard --logdir /home/ubuntu/wmy/Omelette_Workshop/Project_2_Result")
    return {"trace_dir": trace_dir, "tag": tag}


@torch.no_grad()
def profile_no_cache_decode(
    model: MiniGPT,
    prompt_ids: torch.Tensor,                 # (B, T)
    gen_steps: int = 32,
    out_dir: str = "/home/ubuntu/wmy/Omelette_Workshop/Project_2_Result",
    tag: str = "no_cache_decode",
    warmup: int = 1,
    active: int = 6,
) -> Dict[str, Any]:
    """
    Profile: no-cache decode (recompute full history each step).
    WARNING: this can be expensive for large prompt/gen lengths.
    """
    ensure_dir(out_dir)
    device = prompt_ids.device
    model.eval()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    trace_dir = os.path.join(out_dir, tag)
    ensure_dir(trace_dir)

    schedule = torch.profiler.schedule(wait=0, warmup=warmup, active=active, repeat=1)

    B, T = prompt_ids.shape
    tokens = torch.empty((B, T + gen_steps), dtype=torch.long, device=device)
    tokens[:, :T] = prompt_ids

    with torch.inference_mode():
        next_token = torch.randint(0, model.cfg.vocab_size, (B, 1), device=device)

        with torch.profiler.profile(
            activities=activities,
            schedule=schedule,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            total_steps = max(gen_steps, warmup + active)
            for step in range(total_steps):
                tokens[:, T + step:T + step + 1] = next_token
                t_cur = T + step + 1
                logits, _ = model(tokens[:, :t_cur], past_key_values=None, use_cache=False)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                prof.step()

    _print_top_ops(prof, device)
    print(f"\n[Profiler] Trace saved to: {trace_dir}")
    print("打开方式喵：tensorboard --logdir ./profiler_traces")
    return {"trace_dir": trace_dir, "tag": tag}
