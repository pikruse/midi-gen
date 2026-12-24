"""Write new loops with a trained model."""
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from utils.language import BAR_START, PART, PITCH, STACK, Language, Scribe, Slot, to_c
from utils.loops import PART_NAMES
from utils.parts import Note

MAX_TOKENS = 3000  # far longer than any loop. Only here so a broken model can't run forever
SPARE_MEMORY = 2 ** 30  # bytes a Mac GPU may hold on to between steps


@dataclass
class Plan:
    """What's already decided about a loop. The model fills in the rest."""
    parts: Optional[List[str]] = None                                 # parts to write, in order. None: the model decides
    controls: List[int] = field(default_factory=list)                 # from Language.control_tokens
    keep: List[Tuple[str, List[int]]] = field(default_factory=list)   # finished parts, from Language.encode_part
    busy: Dict[str, int] = field(default_factory=dict)                # part -> level, 1 to 4
    vary: Dict[str, float] = field(default_factory=dict)              # part -> how hard to discourage copying an earlier bar
    openings: Dict[str, List[int]] = field(default_factory=dict)      # part -> encoded part to start from
    opening_bars: int = 0                                             # how many bars of it to use


def _script(scribe: Scribe, plan: Plan, lang: Language) -> Iterator[Optional[int]]:
    """Yield each token that's already decided, and None wherever the model should choose."""
    yield from [lang.bos] + plan.controls
    for _, tokens in plan.keep:
        yield from tokens
    planned = iter(plan.parts) if plan.parts is not None else None
    while True:
        if planned is not None:
            name = next(planned, None)
            if name is None:
                yield lang.eos
                return
            yield lang.part0 + PART_NAMES.index(name)
        else:
            yield None
            if scribe.done:
                return
            name = PART_NAMES[scribe.part - 1]
        opening = plan.openings.get(name, []) if plan.opening_bars else []
        yield lang.busy0 + plan.busy[name] - 1 if name in plan.busy else opening[1] if opening else None
        for token in opening[2:]:
            if scribe.kind == PART or scribe.bar >= plan.opening_bars:
                break
            yield token
        while scribe.kind != PART:
            yield None


@torch.no_grad()
def write_loops(model, lang: Language, plans: List[Plan], temperature: float = 1.1, top_p: float = 0.95,
                stay_in_key: bool = True) -> List[Scribe]:
    """
    Write one loop per plan. Scribe.notes(key) turns each into notes.

    top_p drops the least likely pitches and lengths, which are mostly wrong notes. Rhythms are left alone: offbeat
    ones are many and each is rare, so a cutoff there takes the syncopation out (4% of lead notes, 15% in my songs).
    """
    model.eval()
    device = next(model.parameters()).device
    scribes = [Scribe(lang) for _ in plans]
    scripts = [_script(s, p, lang) for s, p in zip(scribes, plans)]
    tokens = torch.zeros((len(plans), MAX_TOKENS), dtype=torch.long, device=device)
    slots = torch.zeros((len(plans), MAX_TOKENS, len(Slot._fields)), dtype=torch.long, device=device)
    caches, finished = None, [False] * len(plans)

    for t in range(MAX_TOKENS):
        chosen = [lang.pad if done else next(script, lang.pad) for script, done in zip(scripts, finished)]
        if None in chosen:
            logits, caches = model(tokens[:, :t], slots[:, :t], caches)
            legal = np.stack([s.legal() if c is None else np.arange(len(lang)) == c for s, c in zip(scribes, chosen)])
            if stay_in_key:
                for row, scribe, c in zip(legal, scribes, chosen):
                    if c is None and scribe.kind in (PITCH, STACK):
                        row[lang.pitch0:lang.control0] &= lang.pitches_in_key[lang.pitch0:lang.control0]
            scores = logits[:, -1].float()
            for row, (scribe, plan) in enumerate(zip(scribes, plans)):
                if scribe.kind == BAR_START and scribe.part:
                    scores[row, lang.copy0:lang.rest] -= plan.vary.get(PART_NAMES[scribe.part - 1], 0)
            cutoff = torch.tensor([[top_p if s.kind in (PITCH, STACK) else 1.0] for s in scribes], device=device)
            picked = _sample(scores, torch.from_numpy(legal).to(device), temperature, cutoff).tolist()
            chosen = [p if c is None else c for p, c in zip(picked, chosen)]
        elif caches is not None:
            _, caches = model(tokens[:, :t], slots[:, :t], caches)

        rows = []
        for i, (scribe, token) in enumerate(zip(scribes, chosen)):
            if finished[i]:
                rows.append((0,) * len(Slot._fields))
                continue
            scribe.put(token)
            finished[i] = scribe.done
            rows.append(scribe.slot())
        if all(finished):
            break
        tokens[:, t] = torch.tensor(chosen, device=device)
        slots[:, t] = torch.tensor(rows, device=device)
        # Each step makes slightly longer caches. PyTorch keeps the old ones for reuse, but they're now too short
        # to be reused, so on a Mac they pile up until 100 loops take 20 GB.
        if device.type == "mps" and torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > SPARE_MEMORY:
            torch.mps.empty_cache()
    return scribes


def _sample(logits, legal, temperature: float, top_p):
    logits = (logits / temperature).masked_fill(~legal, float("-inf"))
    ordered, order = logits.sort(dim=-1, descending=True)
    probs = ordered.softmax(dim=-1)
    drop = probs.cumsum(dim=-1) - probs > top_p  # always keeps the likeliest token
    logits = logits.masked_fill(drop.scatter(1, order, drop), float("-inf"))
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(1)
