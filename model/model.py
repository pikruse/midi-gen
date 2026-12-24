import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

N_KINDS, N_PARTS, N_BARS, N_STEPS = 7, 6, 8, 96  # see utils/language.py
LOOKS = slice(7, 13)                             # slot columns that hold tokens from other places in the loop
PREVIOUS = 13
REACH = 24                                       # intervals up to two octaves each way


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.2
    slots: str = "all"        # none | where | all
    part_attention: bool = True
    shared_traits: bool = True
    intervals: bool = False
    first_pitch: int = 0
    n_pitches: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.d_model
        self.n_heads = config.n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(config.dropout)
        self.part_bias = nn.Parameter(torch.zeros(config.n_heads, N_PARTS, N_PARTS)) if config.part_attention else None

    def forward(self, x, turn_q, turn_k, parts_q, parts_k, causal, cache=None):
        batch, seq, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, seq, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, *turn_q), rotate(k, *turn_k)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        mask = causal
        if self.part_bias is not None:
            bias = parts_q[:, None] @ self.part_bias @ parts_k[:, None].transpose(2, 3)
            mask = bias if causal is None else bias.masked_fill(~causal, float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(batch, seq, d)))
        return x + self.drop(self.mlp(self.norm2(x))), (k, v)


class LoopTransformer(nn.Module):
    def __init__(self, config: ModelConfig, traits: torch.Tensor, legal_kinds: torch.Tensor):
        super().__init__()
        self.config = config
        d = config.d_model
        self.register_buffer("traits", traits.float(), persistent=False)
        self.register_buffer("legal_kinds", legal_kinds, persistent=False)
        self.token = nn.Embedding(config.vocab_size, d)
        self.trait = nn.Linear(traits.shape[1], d, bias=False) if config.shared_traits else None
        if config.slots != "none":
            self.kind, self.part = nn.Embedding(N_KINDS, 32), nn.Embedding(N_PARTS, 32)
            self.bar, self.step = nn.Embedding(N_BARS, 16), nn.Embedding(N_STEPS, 48)
            width = 128
            if config.slots == "all":
                self.look = nn.Embedding(config.vocab_size, 48)
                width += 6 * 48 + 24
            self.situation = nn.Sequential(nn.Linear(width, d), nn.GELU(), nn.Linear(d, d))
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(d)
        if config.intervals:
            # How likely each interval is from seven reference notes, and how likely each looked-up token is to come back.
            self.interval = nn.Linear(d, 7 * (2 * REACH + 1))
            self.again = nn.Linear(d, 6)
            steps = torch.arange(config.n_pitches)
            self.register_buffer("steps", (steps[None] - steps[:, None]).clamp(-REACH, REACH) + REACH, persistent=False)
        self.register_buffer("one_hot", torch.eye(N_PARTS), persistent=False)
        self.register_buffer("note_names", (torch.arange(4096)[:, None] >> torch.arange(12) & 1).float(), persistent=False)
        n = d // config.n_heads // 4
        self.register_buffer("index_freqs", 10000.0 ** (-torch.arange(n).float() / n), persistent=False)
        self.register_buffer("time_freqs", 2 * math.pi / (3.0 * 2.0 ** torch.linspace(0, 11, n)), persistent=False)
        self.apply(self._init)
        for block in self.blocks:
            for layer in (block.proj, block.mlp[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.n_layers) ** 0.5)
        if config.intervals:
            for layer in (self.interval, self.again):
                nn.init.zeros_(layer.weight)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def table(self):
        return self.token.weight + self.trait(self.traits) if self.trait is not None else self.token.weight

    def _turn(self, index, time):
        a = torch.cat([index[..., None] * self.index_freqs, time[..., None] * self.time_freqs], dim=-1)[:, None]
        return a.cos(), a.sin()

    def forward(self, tokens, slots, caches: Optional[List] = None):
        """Full pass, or with caches only the last position."""
        table = self.table()
        index = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
        time, part = slots[..., 4], slots[..., 1]
        start = torch.zeros_like(time[:, :1])
        own_time, own_part = torch.cat([start, time[:, :-1]], 1), torch.cat([start, part[:, :-1]], 1)  # where each token itself sits
        causal = None
        if caches is None:
            causal = index[0, :, None] >= index[0, None, :]
        else:
            # The new position looks back at every token, so own_part stays whole.
            tokens, slots, index, time, own_time, part = (t[:, -1:] for t in (tokens, slots, index, time, own_time, part))
        x = F.embedding(tokens, table)
        if self.config.slots != "none":
            see = [self.kind(slots[..., 0]), self.part(slots[..., 1]), self.bar(slots[..., 2]), self.step(slots[..., 3])]
            if self.config.slots == "all":
                see += [self.look(slots[..., LOOKS]).flatten(2)] + [F.embedding(slots[..., i], self.note_names) for i in (5, 6)]
            x = x + self.situation(torch.cat(see, dim=-1))
        x = self.drop(x)
        turn_q, turn_k, new = self._turn(index, time), self._turn(index, own_time), []
        part, own_part = F.embedding(part, self.one_hot), F.embedding(own_part, self.one_hot)
        for i, block in enumerate(self.blocks):
            x, c = block(x, turn_q, turn_k, part, own_part, causal, None if caches is None else caches[i])
            new.append(c)
        h = self.norm(x)
        logits = F.linear(h, table)
        if self.config.intervals:
            logits = logits + self._relative(h, slots, logits)
        return logits.masked_fill(~self.legal_kinds[slots[..., 0]], -1e4), new

    def _relative(self, h, slots, like):
        """Scores for moving by an interval from notes nearby, and for repeating a token from elsewhere in the loop."""
        c, (batch, seq, _) = self.config, h.shape
        looks = slots[..., LOOKS]
        again = torch.zeros_like(like).scatter_add(2, looks, self.again(h).to(like.dtype) * (looks > 0))
        reference = torch.cat([looks, slots[..., PREVIOUS:PREVIOUS + 1]], dim=-1) - c.first_pitch
        is_pitch = (reference >= 0) & (reference < c.n_pitches)
        moves = self.interval(h).view(batch, seq, 7, -1)
        steps = F.embedding(reference.clamp(0, c.n_pitches - 1), self.steps.float()).long()
        scores = (moves.gather(3, steps) * is_pitch[..., None]).sum(2)
        padded = torch.zeros_like(like)
        padded[..., c.first_pitch:c.first_pitch + c.n_pitches] = scores.to(like.dtype)
        return again + padded
