"""Measure VRAM usage for the original and pruned gemma-4-E2B-it.

Reports, per checkpoint:
  * theoretical bytes = sum(param.numel * dtype.itemsize) for params + buffers
  * VRAM resident after .from_pretrained(device_map='cuda')
  * peak VRAM during a 128-token greedy generation
  * breakdown of the biggest tensors actually on CUDA
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")


def fmt(nbytes: int) -> str:
    return f"{nbytes / 1024**3:.2f} GB"


def measure(label: str, model_id_or_path: str) -> None:
    print(f"\n========== {label}  ({model_id_or_path}) ==========")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    print(f"[vram] baseline before load   : {fmt(base)}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    load_time = time.time() - t0

    # Theoretical: sum every parameter + buffer at its bf16 size, regardless
    # of where it ended up. This is what you'd need if NOTHING were offloaded.
    theory = sum(p.numel() * p.element_size() for p in model.parameters())
    theory += sum(b.numel() * b.element_size() for b in model.buffers())

    # Actually-resident-on-CUDA breakdown.
    on_cuda = {}
    on_cpu_bytes = 0
    for n, p in model.named_parameters():
        nbytes = p.numel() * p.element_size()
        if p.device.type == "cuda":
            on_cuda[n] = nbytes
        else:
            on_cpu_bytes += nbytes
    cuda_param_bytes = sum(on_cuda.values())

    after_load = torch.cuda.memory_allocated()
    print(f"[vram] resident after load    : {fmt(after_load - base)}")
    print(f"[load] {load_time:.1f}s")
    print(f"[size] theoretical bf16 total : {fmt(theory)}")
    print(f"       params on CUDA          : {fmt(cuda_param_bytes)}")
    print(f"       params on CPU (offload) : {fmt(on_cpu_bytes)}")

    # 128-token greedy generation -> peak VRAM (includes KV cache + activations).
    msgs = [{"role": "user", "content": "In one short paragraph, explain what model pruning is."}]
    inputs = tokenizer.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    gen_time = time.time() - t0
    n_new = out.shape[-1] - inputs["input_ids"].shape[-1]
    peak = torch.cuda.max_memory_allocated()
    print(f"[gen ] {n_new} tok in {gen_time:.2f}s ({n_new/gen_time:.1f} tok/s)")
    print(f"[vram] PEAK during generate   : {fmt(peak - base)}")
    print(f"       (gen overhead = {fmt(peak - after_load)})")

    # Top-5 biggest tensors on CUDA.
    print(f"[top 5 CUDA tensors]")
    for n, b in sorted(on_cuda.items(), key=lambda kv: -kv[1])[:5]:
        print(f"        {fmt(b):>9}  {n}")

    # Free everything.
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    total = torch.cuda.get_device_properties(0).total_memory
    print(f"Total VRAM: {fmt(total)}")

    measure("ORIGINAL", "google/gemma-4-E2B-it")
    measure("PRUNED-EN", str(Path("./gemma-4-E2B-it-en").resolve()))


if __name__ == "__main__":
    main()
