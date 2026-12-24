import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = 1024
    dropout: float = 0.1
    # Which tokens carry time. The model reads the beat grid straight from the token ids.
    bar_id: int = 3
    first_position_id: int = 0
    n_positions: int = 96  # steps per bar

    def to_dict(self) -> dict:
        return asdict(self)


def musical_time(x: torch.Tensor, config: ModelConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Work out where in the music each token sits.

    Returns:
        steps since the first bar, and steps since the current bar, both (batch, seq)
    """
    is_bar = x == config.bar_id
    is_position = (x >= config.first_position_id) & (x < config.first_position_id + config.n_positions)
    # Pitches, velocities and durations belong to the last Bar or Position token before them.
    group = (is_bar | is_position).long().cumsum(dim=1)
    values = torch.where(is_position, x - config.first_position_id, 0)
    in_bar = torch.zeros(x.size(0), x.size(1) + 1, dtype=torch.long, device=x.device)
    in_bar = in_bar.scatter_add(1, group, values).gather(1, group)
    bar = (is_bar.long().cumsum(dim=1) - 1).clamp(min=0)
    return bar * config.n_positions + in_bar, in_bar


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position encoding to (batch, heads, seq, head_dim)."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class Block(nn.Module):
    """Pre-norm transformer block with causal self-attention."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.norm1 = nn.LayerNorm(config.d_model)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
        )
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x, cos, sin, cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        batch, seq, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, seq, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        # With a cache we only ever feed one new token, and it may look at everything before it.
        # No dropout here: it would force the slow path, which takes up to 4x longer and twice the memory.
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(batch, seq, dim)))
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x, (k, v)


class MidiTransformer(nn.Module):
    """GPT-style decoder-only transformer for MIDI tokens."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.beat_embedding = nn.Embedding(config.n_positions, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)

        # Half of each attention head measures distance in tokens, the other half in musical time.
        # Musical time makes "same beat, one bar ago" a fixed distance, which is how loops repeat.
        n_freqs = config.d_model // config.n_heads // 4
        token_freqs = 10000.0 ** (-torch.arange(n_freqs).float() / n_freqs)
        periods = 3.0 * 2.0 ** torch.linspace(0, 11, n_freqs)  # from 1/32 note to 64 bars
        self.register_buffer("token_freqs", token_freqs, persistent=False)
        self.register_buffer("time_freqs", 2 * math.pi / periods, persistent=False)

        self.apply(self._init_weights)
        for block in self.blocks:  # keep the residual stream's scale steady as depth grows
            for layer in (block.proj, block.mlp[2]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * config.n_layers) ** 0.5)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: token ids (batch, seq), padded on the right. Causal attention never
               looks ahead, so padding can't affect real tokens and needs no mask.
        Returns:
            logits (batch, seq, vocab_size)
        """
        return self._run(x)[0]

    def _run(self, x: torch.Tensor, caches: Optional[List] = None):
        """Run the full sequence x, or only its last token if caches holds everything before it."""
        steps, in_bar = musical_time(x, self.config)
        index = torch.arange(x.size(1), device=x.device).expand_as(x)
        if caches is not None:
            x, steps, in_bar, index = (t[:, -1:] for t in (x, steps, in_bar, index))
        angles = torch.cat([index[..., None] * self.token_freqs, steps[..., None] * self.time_freqs], dim=-1)
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]  # (batch, 1, seq, head_dim / 2)

        h = self.drop(self.embedding(x) + self.beat_embedding(in_bar))
        new_caches = []
        for i, block in enumerate(self.blocks):
            h, cache = block(h, cos, sin, None if caches is None else caches[i])
            new_caches.append(cache)
        return F.linear(self.norm(h), self.embedding.weight), new_caches  # output shares the embedding weights

    @torch.no_grad()
    def generate(
        self,
        prompt: torch.Tensor,
        allowed_next: torch.Tensor,
        eos_id: int,
        bar_id: int,
        bars: Optional[int] = None,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Continue a batch of equal-length prompts.

        Args:
            prompt: token ids (batch, seq), starting with BOS
            allowed_next: bool table [current, next] of legal transitions
            bars: if set, stop after exactly this many bars (counting any in the prompt)
            max_len: most tokens to return, prompt included (at most max_seq_len)
        Returns:
            token ids (batch, seq). Finished sequences are filled with eos_id.
        """
        self.eval()
        max_len = min(max_len or self.config.max_seq_len, self.config.max_seq_len)
        out, caches = prompt, None
        n_bars = (prompt == bar_id).sum(dim=1)

        while out.size(1) < max_len:
            logits, caches = self._run(out, caches)
            logits = logits[:, -1].float() / temperature
            logits = logits.masked_fill(~allowed_next[out[:, -1]], float("-inf"))
            if bars is not None:
                playing = out[:, -1] != eos_id
                logits[playing & (n_bars < bars), eos_id] = float("-inf")
                # Starting one bar too many is how a sequence says the last bar is over.
                over = playing & (n_bars >= bars)
                logits[over, eos_id] = torch.logaddexp(logits[over, eos_id], logits[over, bar_id])
                logits[over, bar_id] = float("-inf")

            if top_k is not None:
                kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p is not None:
                ordered, order = logits.sort(dim=-1, descending=True)
                probs = ordered.softmax(dim=-1)
                drop = probs.cumsum(dim=-1) - probs > top_p  # always keeps the likeliest token
                logits = logits.masked_fill(drop.scatter(1, order, drop), float("-inf"))

            step = torch.multinomial(logits.softmax(dim=-1), num_samples=1)
            out = torch.cat([out, step], dim=1)
            n_bars += step.squeeze(1) == bar_id
            if (step == eos_id).all():
                break
        return out
