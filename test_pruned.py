"""Load the pruned model and re-run the same generation test as test_load.py."""

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

MODEL_DIR = str(Path("./gemma-4-E2B-it-en").resolve())


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[load] device={device} dtype={dtype} path={MODEL_DIR}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype, device_map=device)
    model.eval()
    print(f"[load] done in {time.time() - t0:.1f}s")
    print(f"[load] parameters={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    print(f"[load] new vocab_size={model.config.text_config.vocab_size}")

    # 1) Tokenizer round-trip on a tricky English string.
    sample = "Café au lait costs €4.50 — “naïve”, isn't it? ☕"
    ids = tokenizer.encode(sample)
    print(f"\n[tok] input    : {sample!r}")
    print(f"[tok] ids       : {ids}")
    print(f"[tok] decode    : {tokenizer.decode(ids)!r}")

    # 2) Generation.
    messages = [{"role": "user", "content": "In one short paragraph, explain what model pruning is."}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(device)

    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    new_tokens = out[0, inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    elapsed = time.time() - t0
    n = new_tokens.shape[-1]
    print(f"\n[gen] {n} tokens in {elapsed:.2f}s ({n / elapsed:.1f} tok/s)")
    print("=" * 60)
    print(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
