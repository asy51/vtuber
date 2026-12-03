"""Vocabulary pruning for the text tower.

The text encoder's parameter count is dominated by one table: 49408 x 384
token embeddings, which is 19M of its 26M parameters and 76 MB of a 104 MB
fp32 export. It is also almost entirely dead weight. A VTuber avatar's prompt
vocabulary -- character descriptions, outfits, expressions, art-style terms --
is a few thousand tokens, and CLIP's tokeniser never emits the rest.

So we keep only the reachable rows and ship a remap table. The browser
tokenises as usual, then maps CLIP ids through `id_map` before the Gather.
Unknown ids collapse to the pruned table's UNK row, which is the correct
behaviour: a token the model has no embedding for carries no information.

This is a far better trade than quantising the table, because it removes rows
rather than degrading all of them -- and `quantize_dynamic` cannot touch a
Gather anyway.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from ..config import TextEncoderConfig
from ..models.text_encoder import TinyTextEncoder


@dataclass
class PrunedVocab:
    """A compact embedding table plus the id remap the client needs."""
    id_map: dict[int, int]
    kept_ids: list[int]
    unk_slot: int

    @property
    def size(self) -> int:
        """Rows in the pruned table, **including** the UNK slot.

        This is the number that must match the exported encoder's
        `vocab_size`; reporting only `len(kept_ids)` under-counts by one.
        """
        return len(self.kept_ids) + 1

    def remap(self, ids: list[int]) -> list[int]:
        return [self.id_map.get(i, self.unk_slot) for i in ids]


def collect_token_ids(prompts: list[str], tokenizer) -> set[int]:
    """Every token id the given prompts can produce."""
    ids: set[int] = set()
    for p in prompts:
        out = tokenizer(p, padding=False, truncation=True, max_length=77)
        ids.update(int(i) for i in out["input_ids"])
    return ids


def prune_text_encoder(
    encoder: TinyTextEncoder,
    keep_ids: set[int],
    *,
    always_keep: tuple[int, ...] = (),
) -> tuple[TinyTextEncoder, PrunedVocab]:
    """Return a copy of `encoder` with only `keep_ids` in its embedding.

    The pruned table gets one extra slot at the end for UNK, initialised to
    the mean of the discarded rows -- a neutral vector rather than noise, so
    an out-of-vocabulary token degrades toward "no opinion".
    """
    kept = sorted(set(keep_ids) | set(always_keep))
    old_w = encoder.token_emb.weight.data
    vocab = old_w.shape[0]
    kept = [i for i in kept if 0 <= i < vocab]
    if not kept:
        raise ValueError("no valid token ids to keep")

    new_size = len(kept) + 1          # +1 for UNK
    unk_slot = new_size - 1

    cfg = TextEncoderConfig(
        vocab_size=new_size, max_len=encoder.cfg.max_len, width=encoder.cfg.width,
        layers=encoder.cfg.layers, heads=encoder.cfg.heads,
    )
    pruned = TinyTextEncoder(cfg)
    pruned.load_state_dict(
        {k: v for k, v in encoder.state_dict().items() if k != "token_emb.weight"},
        strict=False,
    )
    new_w = torch.empty(new_size, encoder.cfg.width, dtype=old_w.dtype)
    new_w[:len(kept)] = old_w[torch.tensor(kept)]

    dropped = sorted(set(range(vocab)) - set(kept))
    new_w[unk_slot] = (old_w[torch.tensor(dropped)].mean(0) if dropped
                       else old_w.mean(0))
    pruned.token_emb = nn.Embedding(new_size, encoder.cfg.width)
    pruned.token_emb.weight.data.copy_(new_w)
    pruned.pos_emb.data.copy_(encoder.pos_emb.data)

    return pruned, PrunedVocab(
        id_map={old: new for new, old in enumerate(kept)},
        kept_ids=kept, unk_slot=unk_slot,
    )


def default_prompt_corpus() -> list[str]:
    """The prompt space this avatar actually spans, for pruning."""
    from ..control.prompt import EMOTION_PROMPTS
    from ..distill.data import IDENTITY_BANK, STYLE_BANK

    extras = [
        "colourful confetti falling, sparkles in the air",
        "golden sparkles, glowing coins, celebratory",
        "dramatic lighting, dynamic action pose, speed lines",
        "small floating hearts, warm glow",
        "looking at viewer, upper body, portrait, centered",
        "blue hair", "red hair", "green eyes", "long hair", "short hair",
        "hoodie", "school uniform", "dress", "jacket", "scarf", "hat",
        "smiling", "blushing", "crying", "laughing", "pouting",
    ]
    return list(IDENTITY_BANK) + list(STYLE_BANK) + list(EMOTION_PROMPTS.values()) + extras
