# Dev Log — gemma-4-prune

## 2026-04-21

### Goal
Load `google/gemma-4-E2B-it` and verify end-to-end inference on the local box (RTX 4060, 8 GB).
Eventually use this as the baseline for pruning experiments (project name: `gemma-4-prune`).

### Environment
- OS: Windows 11, bash via Git Bash
- GPU: NVIDIA RTX 4060 (8 GB VRAM), driver 572.16, CUDA 12.8
- Python: 3.12 (uv-managed venv)
- Package manager: `uv` (project initialized with `uv init`)

### Dependencies installed
| Package | Version |
| --- | --- |
| torch | 2.11.0+cu128 (PyTorch CUDA 12.8 index) |
| transformers | 5.5.4 |
| accelerate | latest |
| huggingface_hub | 1.11.0 |

Install commands:
```bash
uv init --python 3.12 --no-readme
uv add torch --index https://download.pytorch.org/whl/cu128
uv add transformers accelerate huggingface_hub
```

### Sanity check
```
torch 2.11.0+cu128
cuda True
device NVIDIA GeForce RTX 4060
```

### Test script
`test_load.py` — loads the IT variant in bf16, runs a single greedy 128-token generation
from a chat-templated prompt, and reports wall time + tokens/s.

Notes / decisions:
- Picked the **`-it`** (instruction-tuned) variant since the test prompt is a chat-style
  question. The base `gemma-4-E2B` would still load but would not follow instructions.
- bf16 on CUDA — 4060 supports it, halves VRAM vs fp32, no scaler needed.
- Greedy decoding (`do_sample=False`) for reproducibility in this smoke test.

### Run — results
```
[load] device=cuda dtype=torch.bfloat16 model=google/gemma-4-E2B-it
[load] done in 104.2s          # includes first-time download
[load] parameters=5.10B
[gen] 81 tokens in 36.73s (2.2 tok/s)
```

Sample output for prompt *"In one short paragraph, explain what model pruning is."*:
> Model pruning is a technique used in machine learning to reduce the size and
> computational cost of a trained neural network by removing unnecessary or redundant
> connections, neurons, or filters. This process involves identifying and eliminating
> parameters that contribute minimally to the model's overall performance, resulting
> in a smaller, faster, and more efficient model that can be deployed more easily on
> resource-constrained devices without a significant loss in accuracy.

### Observations
- **Total parameters: 5.10 B.** The "E2B" tag means *effective* 2 B activated params
  (per-token compute is MatFormer-style), not total. Full weight count is what drives
  VRAM pressure for pruning work — this is the number to plan around.
- **Throughput is poor (2.2 tok/s).** 5.1 B × bf16 ≈ **10.2 GB** of weights, but the
  4060 only has **8 GB** VRAM. Transformers/accelerate is falling back to shared
  system memory over PCIe, which kills decode speed. Options for next session:
  1. 4-bit load via `bitsandbytes` (≈ 2.6 GB, fits comfortably) — fastest path to a
     usable baseline on this box.
  2. Offload a couple of layers to CPU explicitly with a custom `device_map`.
  3. Switch to the E2B *base* model once we move from smoke-testing to pruning, since
     we'll want raw weights rather than the IT post-training.
- **Windows symlink warning** from HF hub — harmless, just disables the dedup
  optimization. Can silence with `HF_HUB_DISABLE_SYMLINKS_WARNING=1` if noisy.
- `torch_dtype` is deprecated in transformers 5.x — rename to `dtype` in the next
  iteration of the script.

### Status
- [x] uv env ready (torch cu128 + transformers 5.5.4)
- [x] gemma-4-E2B-it loads on CUDA
- [x] End-to-end generation produces coherent output
- [ ] Follow-up: quantized load for usable throughput before starting prune experiments

---

## 2026-04-21 — vocab prune dry-run

Goal: figure out how many embedding rows we can drop if we restrict the model to
English. **No weights touched yet** — this is just a tokenizer-level classification.

### Filter (`prune_dryrun.py`)
For each of the 262 144 tokens in the tokenizer:
1. **byte_fb**  — matches `<0xXX>`, always KEEP (preserves UTF-8 byte fallback so
   weird input never blows up).
2. **special** — `<bos>`, `<eos>`, `<pad>`, `<unk>`, `<unusedNNNN>`, `<|think|>`,
   `<|image>`, `<|audio>`, `<|tool>`, etc. Detected by `tokenizer.all_special_ids`
   ∪ `added_tokens_decoder` ∪ a `<...>` regex. Always KEEP.
3. **english** — strip leading SP whitespace marker `▁` (U+2581), then KEEP iff
   every remaining char is one of: ASCII (0x00–0x7F) ∪ Latin-1 supplement
   (0xA0–0xFF) ∪ a small allowlist of curly quotes / em-dash / ellipsis /
   currency / © ® ™ / NBSP family.
4. **drop** — everything else.

### Result
| bucket   | count   | % of vocab |
|----------|---------|------------|
| special  | 6 325   |  2.4%      |
| byte_fb  |   256   |  0.1%      |
| english  | 152 601 | 58.2%      |
| **drop** | **102 962** | **39.3%** |

Sanity checks pass: `<bos>`, `<eos>`, `<pad>`, `<unk>` all land in `special`.

### Drop-pile composition (by leading script)
```
CJK            20 132     Hangul         4 561
Devanagari     13 743     Thai           2 177
Cyrillic       13 395     Katakana       2 002
Bengali         9 979     Hiragana       1 974
Arabic          8 282     Greek          1 402
                          Latin-Ext-A    1 195   ← e.g. ā ē ī ō ū (Māori, transliteration)
                          Emoji/Symbols  1 087
                          Hebrew           831
                          Tamil          ~2 000 (mis-bucketed under "Other")
                          + long tail
```
Latin-Ext-A is the only judgement call — covers things like `ā ē ī ō ū` used in
English transliteration (Māori, scientific names). Currently dropping. Cheap to
add back later if it costs perplexity.

### Sample inspections
- **kept (english):** `▁tome`, `athlete`, `▁Aloe`, `▁polyg`, `▁Stub`, `▁atomic`,
  `▁Servers`, `▁saint`, `maketitle`, `oooooooo`, `Newman`, `ázej` ✓
- **dropped:** `▁něj`, `▁дизайнер`, `学家`, `▁महसूस`, `危害`, `▁ভোগ্যের`, `댕`,
  `▁内容`, `▁ヨ`, `蚓` ✓ (all clearly non-English)

### Param savings (revised after PLE inspection)
Initial estimate only counted `embed_tokens` + tied `lm_head`. Wrong — Gemma 4
inherits Gemma 3n's **Per-Layer Embedding (PLE)**, which is *also* indexed by
`token_id` and is the dominant chunk of the model.

Two per-token-indexed tensors (verified by reading `model.safetensors`):

| tensor                                       | shape           | params  |
|----------------------------------------------|-----------------|---------|
| `language_model.embed_tokens.weight` (tied with `lm_head`) | `[262144, 1536]`  | 402.7 M |
| `language_model.embed_tokens_per_layer.weight` (PLE) | `[262144, 8960]`  | 2 348.8 M |
| **per-token total**                          |                 | **2 751.5 M** |

`8960 = num_hidden_layers (35) × hidden_size_per_layer_input (256)` packed into
one table. The non-embedding per-layer modules (`per_layer_input_gate`,
`per_layer_projection`, `post_per_layer_input_norm`,
`per_layer_model_projection`) are **not** per-token and are untouched.

**Per-token embeddings = 53.9% of the entire 5.10 B model.** Pruning 102 962
tokens (39.3%) saves:

| chunk      | saved   |
|------------|---------|
| `embed_tokens`           | 158.1 M |
| `embed_tokens_per_layer` | 922.5 M |
| **total saved**          | **1 080.6 M ≈ 1.08 B params** |

**Model shrinks: 5.10 B → ~4.02 B (21.2% smaller).** Most of that lives in the
PLE — which is exactly the chunk Gemma 3n was designed to keep on CPU and
stream — so the disk/RAM win is the headline number; VRAM-resident savings are
the smaller `embed_tokens` chunk plus a thinner `lm_head` projection at decode.

### Decisions
1. **DROP** all `<unusedNNNN>` reserved slots.
2. **ADD BACK** Latin-Extended-A (`ā ē ī ō ū` etc.) for English transliteration.
3. **PAD** new vocab_size up to next multiple of **256**.

---

## 2026-04-21 — actual prune

### Tooling (`prune.py`)
Single script, five steps:
1. Classify all 262 144 tokens; drop `<unused>` + non-English; sort kept old IDs.
2. Rebuild `tokenizer.json`: filter `vocab` and `merges` (drop merge `[a, b]`
   if any of `a`, `b`, `a+b` not in kept set), remap `added_tokens` IDs.
3. Stream weights from `model.safetensors`, `index_select` rows of
   `embed_tokens` and `embed_tokens_per_layer`, append zero pad rows up to the
   PAD_TO multiple, copy every other tensor as-is.
4. Update `text_config.{vocab_size, vocab_size_per_layer_input}` and remap
   *every* token-ID reference in the top-level config (`audio_token_id`,
   `boa_/boi_/eoa_/eoi_token_id`, `image_/video_token_id`, `eos_token_id`)
   plus `generation_config`. Also remap `tokenizer_config.json`'s
   `added_tokens_decoder`.
5. Save to `./gemma-4-E2B-it-en/`.

### Gotcha hit during the run
Initial draft asserted that *all* added_tokens kept their original IDs.
Wrong — only BOS/EOS/PAD/UNK/MASK live below the first `<unused>`. After
dropping unused slots, `<|tool>` 46 → 5, `<turn|>` 106 → 17, etc. Fix: remap
added_tokens AND every config field that points at an ID. Specifically:

```
audio_token_id 258881 -> 155905
boa_token_id   256000 -> 155903
boi_token_id   255999 -> 155902
eoa_token_id   258883 -> 155907
eoi_token_id   258882 -> 155906
image_token_id 258880 -> 155904
video_token_id 258884 -> 155908
eos_token_id   [1, 106]      -> [1, 17]      (config)
eos_token_id   [1, 106, 50]  -> [1, 17, 10]  (generation_config)
```

### Final numbers
| metric                  | original   | pruned     | delta       |
|-------------------------|-----------:|-----------:|-------------|
| `model.safetensors`     |  10.25 GB  |   8.02 GB  | **−21.7%**  |
| total parameters        |   5.10 B   |   3.99 B   | **−21.8%**  |
| vocab size              | 262 144    | 156 160    | −40.4%      |
| BPE merges              | 514 906    | 388 702    | −24.5%      |
| load time (cached)      |  104 s     |  18.7 s    | **5.6×**    |
| decode (4060, bf16)     |  2.2 tok/s |  9.7 tok/s | **4.4×**    |
| greedy output (same prompt) | reference | identical | byte-equal |

### Verification (`test_pruned.py`)
- Tokenizer round-trip on `"Café au lait costs €4.50 — "naïve", isn't it? ☕"`
  → byte-perfect decode. (Latin-Ext-A handles `naïve`; typography allowlist
  handles `€ — "`; byte-fallback handles ☕.)
- Greedy generation on the prune-explanation prompt produces the **exact same**
  tokens as the unpruned model — sanity check that we didn't perturb the parts
  of the embedding table that English actually touches.
- Speedup explanation: 5.10 B × bf16 ≈ 10.2 GB exceeded the 4060's 8 GB and was
  paging over PCIe. 3.99 B × bf16 ≈ 8.0 GB sits close to fitting (PLE chunk
  may still be partly host-resident, but the hot path stays on-GPU).

### Status
- [x] Vocab prune end-to-end (script: `prune.py`)
- [x] Pruned model loads via `from_pretrained` and generates correctly
- [x] Latin-Ext-A + typography allowlist preserved English typography
- [ ] Next: real perplexity / quality eval on an English benchmark before any
      further structural pruning


