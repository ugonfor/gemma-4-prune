"""Load google/gemma-4-E2B-it and run a quick generation test."""

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-4-E2B-it"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[load] device={device} dtype={dtype} model={MODEL_ID}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map=device,
    )
    model.eval()
    print(f"[load] done in {time.time() - t0:.1f}s")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[load] parameters={n_params / 1e9:.2f}B")

    messages = [
        {"role": "user", "content": "In one short paragraph, explain what model pruning is."},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(device)

    t0 = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )
    new_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    elapsed = time.time() - t0
    n_new = new_tokens.shape[-1]
    print(f"[gen] {n_new} tokens in {elapsed:.2f}s ({n_new / elapsed:.1f} tok/s)")
    print("=" * 60)
    print(text)
    print("=" * 60)


if __name__ == "__main__":
    main()
