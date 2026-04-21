"""Dry-run vocab prune for gemma-4-E2B-it.

Classifies every token in the tokenizer into:
  * special  -> always keep (BOS/EOS/PAD, chat template, multimodal sentinels, ...)
  * byte_fb  -> always keep (<0x00>..<0xFF> SentencePiece byte fallback)
  * english  -> keep (SP whitespace marker stripped, then ASCII + Latin-1 + small
                punctuation allowlist for curly quotes / dashes / ellipsis / etc.)
  * drop     -> everything else (CJK, Hangul, Cyrillic, Arabic, Devanagari, ...)

Prints counts, samples, and an estimated parameter saving. Does NOT modify the
model. Run from the project root with `uv run python prune_dryrun.py`.
"""

import random
import re
import sys
from collections import Counter

from transformers import AutoConfig, AutoTokenizer

# Windows consoles default to cp949/cp1252 and choke on ▁ etc.
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

MODEL_ID = "google/gemma-4-E2B-it"

SP_PREFIX = "▁"  # SentencePiece whitespace marker
BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
# Reserved/control tokens Gemma uses: <bos>, <eos>, <pad>, <unk>,
# <unused0>..<unused...>, <start_of_turn>, <|think|>, <|image>, ...
RESERVED_RE = re.compile(r"^<\|?[^>]*\|?>$")

# Common non-ASCII characters that legitimately appear in English text.
ALLOWED_EXTRA = set(
    "‘’‚‛"  # ' ' ‚ ‛  curly single quotes
    "“”„‟"  # " " „ ‟  curly double quotes
    "–—―"        # – — ―   en/em/horizontal dash
    "…"                    # …       ellipsis
    "‐‑‒"        # ‐ ‑ ‒   hyphen variants
    "•‣⁃"        # • ‣ ⁃   bullets
    "′″"              # ′ ″     prime / double prime
    "   ​ "  # NBSP, thin/hair/ZW/narrow-NBSP
    "€£¥¢"  # € £ ¥ ¢
    "©®™"        # © ® ™
)


def classify(tok: str, special_ids: set[int], tok_id: int) -> str:
    if BYTE_FALLBACK_RE.match(tok):
        return "byte_fb"
    if tok_id in special_ids or RESERVED_RE.match(tok):
        return "special"

    body = tok.lstrip(SP_PREFIX)
    if not body:                     # pure-whitespace token (just ▁)
        return "english"

    for ch in body:
        cp = ord(ch)
        if cp < 0x80:                # ASCII
            continue
        if 0xA0 <= cp <= 0xFF:       # Latin-1 supplement (café, naïve, ¡, ¿, °, µ, ...)
            continue
        if ch in ALLOWED_EXTRA:
            continue
        return "drop"
    return "english"


def main() -> None:
    print(f"[load] tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    config = AutoConfig.from_pretrained(MODEL_ID)

    text_config = config.text_config                     # multimodal: vocab lives here

    vocab = tokenizer.get_vocab()                        # {str: int}
    id_to_tok = {i: t for t, i in vocab.items()}

    special_ids: set[int] = set(tokenizer.all_special_ids)
    # added_tokens_decoder catches chat template / multimodal sentinels
    # that aren't in `all_special_ids` but are reserved.
    for tid in getattr(tokenizer, "added_tokens_decoder", {}):
        special_ids.add(int(tid))

    buckets: dict[str, list[int]] = {"special": [], "byte_fb": [], "english": [], "drop": []}
    for tid, tok in id_to_tok.items():
        buckets[classify(tok, special_ids, tid)].append(tid)

    total = len(id_to_tok)
    counts = {k: len(v) for k, v in buckets.items()}
    kept = counts["special"] + counts["byte_fb"] + counts["english"]
    dropped = counts["drop"]

    print(f"\n[vocab]  total tokens in tokenizer : {total}")
    print(f"         text_config.vocab_size     : {text_config.vocab_size}")
    print(f"         (padding rows in embed)    : {text_config.vocab_size - total}")
    print()
    print(f"[bucket] special    : {counts['special']:>7}")
    print(f"         byte_fb    : {counts['byte_fb']:>7}")
    print(f"         english    : {counts['english']:>7}")
    print(f"         drop       : {counts['drop']:>7}")
    print(f"         -------    --------")
    print(f"         keep total : {kept:>7}  ({100 * kept / total:.1f}%)")
    print(f"         drop total : {dropped:>7}  ({100 * dropped / total:.1f}%)")

    # Sanity check: the canonical specials must survive.
    for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
        tok = getattr(tokenizer, name, None)
        tid = getattr(tokenizer, name + "_id", None)
        verdict = "KEEP" if tid in special_ids else "??"
        print(f"[check]  {name:>10} = {tok!r:<20} id={tid}  -> {verdict}")

    # Samples
    rng = random.Random(0)

    def sample(name: str, n: int = 20) -> None:
        ids = buckets[name]
        picks = rng.sample(ids, min(n, len(ids)))
        shown = ", ".join(repr(id_to_tok[i]) for i in picks)
        print(f"\n[sample {name:<7}] {shown}")

    sample("special", 12)
    sample("byte_fb", 8)
    sample("english", 20)
    sample("drop", 25)

    # Quick script-distribution view of the dropped pile so we can see
    # what languages we're actually shedding.
    script_counts: Counter[str] = Counter()
    for tid in buckets["drop"]:
        body = id_to_tok[tid].lstrip(SP_PREFIX)
        if not body:
            continue
        cp = ord(body[0])
        if 0x0400 <= cp <= 0x04FF: bucket = "Cyrillic"
        elif 0x0590 <= cp <= 0x05FF: bucket = "Hebrew"
        elif 0x0600 <= cp <= 0x06FF: bucket = "Arabic"
        elif 0x0900 <= cp <= 0x097F: bucket = "Devanagari"
        elif 0x0980 <= cp <= 0x09FF: bucket = "Bengali"
        elif 0x0E00 <= cp <= 0x0E7F: bucket = "Thai"
        elif 0x3040 <= cp <= 0x309F: bucket = "Hiragana"
        elif 0x30A0 <= cp <= 0x30FF: bucket = "Katakana"
        elif 0x3400 <= cp <= 0x9FFF: bucket = "CJK"
        elif 0xAC00 <= cp <= 0xD7AF: bucket = "Hangul"
        elif 0xF900 <= cp <= 0xFAFF: bucket = "CJK-compat"
        elif 0x0100 <= cp <= 0x017F: bucket = "Latin-Ext-A"
        elif 0x0180 <= cp <= 0x024F: bucket = "Latin-Ext-B"
        elif 0x0370 <= cp <= 0x03FF: bucket = "Greek"
        elif cp >= 0x1F000:          bucket = "Emoji/Symbols"
        else:                        bucket = f"Other(U+{cp:04X})"
        script_counts[bucket] += 1

    print("\n[drop by leading script]")
    for name, n in script_counts.most_common():
        print(f"  {name:<16} {n:>7}")

    # Param-saving estimate. Gemma ties embed_tokens & lm_head, so dropped
    # rows save once (one matrix), not twice.
    hidden = text_config.hidden_size
    tied = getattr(text_config, "tie_word_embeddings", True)
    multiplier = 1 if tied else 2
    saved_params = dropped * hidden * multiplier
    total_embed_params = total * hidden * multiplier
    print(
        f"\n[savings] hidden={hidden}  tied={tied}  "
        f"matrices_affected={multiplier}"
    )
    print(
        f"          embed/lm_head params  : {total_embed_params/1e6:>8.1f} M  "
        f"(of 5.10 B = {100*total_embed_params/5.10e9:.1f}%)"
    )
    print(
        f"          would-be saved        : {saved_params/1e6:>8.1f} M  "
        f"({100*saved_params/5.10e9:.2f}% of full model)"
    )


if __name__ == "__main__":
    main()
