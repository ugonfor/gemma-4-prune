"""Vocabulary prune for google/gemma-4-E2B-it -> ./gemma-4-E2B-it-en.

Decisions baked in (from DEVLOG):
  * DROP all <unusedNNNN> reserved slots (unused in the released checkpoint).
  * KEEP Latin-Extended-A (ā ē ī ō ū etc.) for English transliteration.
  * Pad new vocab_size up to the next multiple of 256.
  * Keep all <bos>/<eos>/<pad>/<unk>/<mask>/chat-template/multimodal tokens.
  * Keep all 256 byte-fallback <0xXX> tokens.
  * Touch the two per-token tables only:
      - embed_tokens.weight              [V, 1536]   (tied with lm_head)
      - embed_tokens_per_layer.weight    [V, 8960]   (PLE)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

MODEL_ID = "google/gemma-4-E2B-it"
OUT_DIR = Path("./gemma-4-E2B-it-en").resolve()
PAD_TO = 256

SP_PREFIX = "▁"
BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
RESERVED_RE = re.compile(r"^<\|?[^>]*\|?>$")
UNUSED_RE = re.compile(r"^<unused\d+>$")

ALLOWED_EXTRA = set(
    "‘’‚‛“”„‟–—―…‐‑‒•‣⁃′″   ​ €£¥¢©®™"
)


def is_english_char(ch: str) -> bool:
    cp = ord(ch)
    if cp < 0x80:                       # ASCII
        return True
    if 0xA0 <= cp <= 0xFF:              # Latin-1 Supplement
        return True
    if 0x100 <= cp <= 0x17F:            # Latin Extended-A  (added per decision)
        return True
    return ch in ALLOWED_EXTRA


def keep_token(tok: str, tid: int, special_ids: set[int]) -> bool:
    if UNUSED_RE.match(tok):                     # explicit DROP
        return False
    if BYTE_FALLBACK_RE.match(tok):              # KEEP byte fallback
        return True
    if tid in special_ids or RESERVED_RE.match(tok):
        return True
    body = tok.lstrip(SP_PREFIX)
    return all(is_english_char(c) for c in body) if body else True


# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. classify ---------------------------------------------------------
    print(f"[step 1/5] classifying tokens")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    config = AutoConfig.from_pretrained(MODEL_ID)
    vocab = tokenizer.get_vocab()
    id_to_tok = {i: t for t, i in vocab.items()}
    special_ids = set(tokenizer.all_special_ids) | {
        int(tid) for tid in getattr(tokenizer, "added_tokens_decoder", {})
    }

    kept_old_ids = sorted(
        tid for tid, tok in id_to_tok.items() if keep_token(tok, tid, special_ids)
    )
    n_kept = len(kept_old_ids)
    n_padded = ((n_kept + PAD_TO - 1) // PAD_TO) * PAD_TO
    print(f"           kept    : {n_kept}")
    print(f"           dropped : {len(id_to_tok) - n_kept}")
    print(f"           padded  : {n_padded} (next multiple of {PAD_TO})")

    old_to_new: dict[int, int] = {old: new for new, old in enumerate(kept_old_ids)}
    # BOS/EOS/PAD live at IDs 0/1/2 (below the first <unused>) — they stay put.
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        old = getattr(tokenizer, name)
        assert old_to_new[old] == old, f"{name}: {old} -> {old_to_new[old]}"
    # Higher special tokens *do* shift (e.g. <|tool> 46 -> 5 once unused 5..45
    # are dropped). All references in config + tokenizer get remapped below.

    # --- 2. rebuild tokenizer.json ------------------------------------------
    print(f"[step 2/5] rebuilding tokenizer.json")
    tk_path = hf_hub_download(MODEL_ID, "tokenizer.json")
    tk = json.load(open(tk_path, encoding="utf-8"))
    old_vocab: dict[str, int] = tk["model"]["vocab"]
    kept_strs = {id_to_tok[i] for i in kept_old_ids}

    new_vocab = {tok: old_to_new[old_id] for tok, old_id in old_vocab.items() if old_id in old_to_new}
    assert len(new_vocab) == n_kept, f"vocab rebuild lost tokens: {len(new_vocab)} vs {n_kept}"
    tk["model"]["vocab"] = new_vocab

    old_merges = tk["model"]["merges"]
    # A merge a+b -> c is valid only if all three survive.
    new_merges = [
        [a, b] for a, b in old_merges
        if a in kept_strs and b in kept_strs and (a + b) in kept_strs
    ]
    print(f"           merges  : {len(old_merges)} -> {len(new_merges)} "
          f"(dropped {len(old_merges) - len(new_merges)})")
    tk["model"]["merges"] = new_merges

    # Remap added_tokens IDs.
    remapped_added = []
    for at in tk.get("added_tokens", []):
        assert at["id"] in old_to_new, f"added token dropped: {at}"
        at = dict(at)
        at["id"] = old_to_new[at["id"]]
        remapped_added.append(at)
    tk["added_tokens"] = remapped_added

    with open(OUT_DIR / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tk, f, ensure_ascii=False)
    # chat_template + processor_config are string-keyed, copy verbatim.
    for name in ("chat_template.jinja", "processor_config.json"):
        try:
            src = hf_hub_download(MODEL_ID, name)
            (OUT_DIR / name).write_bytes(Path(src).read_bytes())
        except Exception as e:
            print(f"           skip {name}: {e}")
    # tokenizer_config.json: added_tokens_decoder is keyed by string IDs - remap.
    tk_cfg_src = hf_hub_download(MODEL_ID, "tokenizer_config.json")
    tk_cfg = json.load(open(tk_cfg_src, encoding="utf-8"))
    if "added_tokens_decoder" in tk_cfg:
        tk_cfg["added_tokens_decoder"] = {
            str(old_to_new[int(k)]): v
            for k, v in tk_cfg["added_tokens_decoder"].items()
            if int(k) in old_to_new
        }
    with open(OUT_DIR / "tokenizer_config.json", "w", encoding="utf-8") as f:
        json.dump(tk_cfg, f, ensure_ascii=False, indent=2)

    # --- 3. slice the two per-token embedding tables -------------------------
    print(f"[step 3/5] slicing embed tables (downloading 5.10B-param shard)")
    from safetensors import safe_open
    weights_path = hf_hub_download(MODEL_ID, "model.safetensors")

    EMBED = "model.language_model.embed_tokens.weight"
    PLE   = "model.language_model.embed_tokens_per_layer.weight"

    t0 = time.time()
    new_state: dict[str, torch.Tensor] = {}
    idx = torch.tensor(kept_old_ids, dtype=torch.long)
    with safe_open(weights_path, framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k == EMBED:
                pruned = t.index_select(0, idx)            # [n_kept, 1536]
                pad = torch.zeros(n_padded - n_kept, t.shape[1], dtype=t.dtype)
                new_state[k] = torch.cat([pruned, pad], dim=0).contiguous()
                print(f"           {k}: {tuple(t.shape)} -> {tuple(new_state[k].shape)}")
            elif k == PLE:
                pruned = t.index_select(0, idx)            # [n_kept, 8960]
                pad = torch.zeros(n_padded - n_kept, t.shape[1], dtype=t.dtype)
                new_state[k] = torch.cat([pruned, pad], dim=0).contiguous()
                print(f"           {k}: {tuple(t.shape)} -> {tuple(new_state[k].shape)}")
            else:
                new_state[k] = t
    print(f"           sliced in {time.time() - t0:.1f}s, "
          f"{len(new_state)} tensors total")

    # --- 4. update + save config --------------------------------------------
    print(f"[step 4/5] writing config + weights")
    config.text_config.vocab_size = n_padded
    config.text_config.vocab_size_per_layer_input = n_padded
    # text_config.{bos,eos,pad}_token_id stay (0/1/2 unchanged by remap).

    # Top-level multimodal & EOS references all index into the embedding table.
    def remap(v):
        if isinstance(v, list):
            return [old_to_new[i] if i in old_to_new else i for i in v]
        if isinstance(v, int):
            return old_to_new.get(v, v)
        return v

    for k in (
        "audio_token_id", "boa_token_id", "boi_token_id",
        "eoa_token_id", "eoa_token_index", "eoi_token_id",
        "eos_token_id", "image_token_id", "video_token_id",
    ):
        if hasattr(config, k):
            old = getattr(config, k)
            new = remap(old)
            if new != old:
                print(f"           remap config.{k}: {old} -> {new}")
            setattr(config, k, new)

    config.save_pretrained(OUT_DIR)

    # generation_config also references token IDs.
    try:
        from transformers import GenerationConfig
        gc = GenerationConfig.from_pretrained(MODEL_ID)
        for k in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id"):
            if hasattr(gc, k) and getattr(gc, k) is not None:
                old = getattr(gc, k)
                new = remap(old)
                if new != old:
                    print(f"           remap gen.{k}: {old} -> {new}")
                setattr(gc, k, new)
        gc.save_pretrained(OUT_DIR)
    except Exception as e:
        print(f"           skip generation_config: {e}")

    save_file(new_state, str(OUT_DIR / "model.safetensors"), metadata={"format": "pt"})

    # --- 5. report sizes ----------------------------------------------------
    print(f"[step 5/5] done -> {OUT_DIR}")
    src_bytes = Path(weights_path).stat().st_size
    dst_bytes = (OUT_DIR / "model.safetensors").stat().st_size
    print(f"           model.safetensors  {src_bytes/1e9:.2f} GB -> "
          f"{dst_bytes/1e9:.2f} GB  "
          f"(saved {(src_bytes - dst_bytes)/1e9:.2f} GB, "
          f"-{100*(src_bytes - dst_bytes)/src_bytes:.1f}%)")


if __name__ == "__main__":
    main()
