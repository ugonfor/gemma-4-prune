# gemma-4-prune

English-only **vocabulary prune** of [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it).

The pruned model is published at
**[ugonfor/gemma-4-E2B-it-en](https://huggingface.co/ugonfor/gemma-4-E2B-it-en)** —
**5.10 B → 3.99 B params (−21.8%)**, **10.25 GB → 8.02 GB on disk**, no
fine-tuning, byte-identical greedy output on the validation prompt.

## Why it works so well on Gemma 4

E-class Gemma 4 uses **Per-Layer Embeddings (PLE)**: a
`[vocab_size, num_layers × hidden_size_per_layer_input]` table that adds a small
embedding to the residual stream at every decoder layer. Because PLE is indexed
by `token_id`, vocab pruning shrinks it *per layer*, not just at the input — so
removing 39% of the vocab removes 21.8% of the **whole model**, dominated by
the PLE chunk:

| component                              | original     | pruned       |
|----------------------------------------|--------------|--------------|
| `embed_tokens` (tied with `lm_head`)   | 0.75 GB      | 0.45 GB      |
| `embed_tokens_per_layer` (PLE)         | **4.38 GB**  | **2.61 GB**  |
| 35 transformer layers (combined)       | 4.38 GB      | 4.38 GB      |
| **bf16 footprint**                     | **9.51 GB**  | **7.44 GB**  |

On an 8 GB RTX 4060, the original spills into shared system memory and decodes
at **~2.2 tok/s**; the pruned model fits resident and decodes at
**~10 tok/s** (4.4× speedup), measured by `measure_vram.py`.

## Files

| file                | what it does                                                    |
|---------------------|-----------------------------------------------------------------|
| `prune.py`          | The actual prune (single script, ~200 lines).                   |
| `prune_dryrun.py`   | Classifies the vocab and prints kept/dropped counts + samples.  |
| `test_load.py`      | Loads the **original** model and runs a 128-tok greedy generation. |
| `test_pruned.py`    | Same generation against the **pruned** model.                   |
| `measure_vram.py`   | Measures theoretical + resident + peak VRAM for both checkpoints. |
| `push.py`           | Uploads the pruned folder to Hugging Face.                      |
| `DEVLOG.md`         | Step-by-step development log (the *why* behind every decision). |

## Reproduce

```bash
uv sync
uv run python prune_dryrun.py    # see what would get dropped
uv run python prune.py           # ~30s on a fast disk; writes ./gemma-4-E2B-it-en/
uv run python test_pruned.py     # sanity-check the result
uv run python measure_vram.py    # before/after VRAM + tok/s on your GPU
```

The keep-set is documented in `DEVLOG.md`: ASCII + Latin-1 + Latin-Extended-A +
small typography allowlist (`— "" '' € … © ®` etc.) + all special tokens + 256
byte-fallback tokens. `<unusedNNNN>` reserved slots are dropped. Final vocab
size is padded to a multiple of 256 for kernel alignment.

## License & attribution

The base model is governed by the
[Gemma Terms of Use](https://ai.google.dev/gemma/docs/gemma_4_license)
(Apache 2.0). The pruned weights and this code are released under the same
terms. Original model: Google DeepMind.
