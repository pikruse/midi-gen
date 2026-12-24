"""
Measure how a loop feels, so "the bass has no bounce" becomes a number you can
compare with your own songs.
"""
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from utils.parts import BAR, BEAT, MAJOR_SCALE, Note

Parts = Sequence[Tuple[str, Sequence[Note]]]


def _rhythms(notes: Sequence[Note]) -> List[frozenset]:
    bars = defaultdict(set)
    for start, _, _ in notes:
        bars[start // BAR].add(start % BAR)
    return [frozenset(bars[b]) for b in sorted(bars)]


def measure(parts: Parts, key: int) -> Dict[str, float]:
    """Numbers for one loop. Everything is a share from 0 to 1, except hits per bar and range."""
    found = {}
    scale = {(d + key) % 12 for d in MAJOR_SCALE}
    everything = [n for _, notes in parts for n in notes]
    found["in key"] = np.mean([p % 12 in scale for _, _, p in everything])
    harmony = [n for name, notes in parts if name in ("bass", "chords") for n in notes]
    seen = set()
    for name, notes in parts:
        if name in seen or len(notes) < 4:
            continue
        seen.add(name)
        line = {}
        for start, _, pitch in notes:  # one pitch per hit: the lowest for the bass, the highest for the rest
            line[start] = min(line.get(start, 999), pitch) if name == "bass" else max(line.get(start, 0), pitch)
        starts, rhythms = sorted(line), _rhythms(notes)
        found[f"{name}/hits per bar"] = len(starts) / len(rhythms)
        found[f"{name}/off the beat"] = np.mean([s % BEAT != 0 for s in starts])
        found[f"{name}/syncopated"] = np.mean([s % (BEAT // 2) != 0 for s in starts])
        found[f"{name}/in key"] = np.mean([p % 12 in scale for _, _, p in notes])
        if len(rhythms) > 1:
            found[f"{name}/rhythm returns"] = np.mean([max(len(a & b) / len(a | b) for b in rhythms[:i])
                                                       for i, a in enumerate(rhythms) if i])
        if name != "chords" and len(starts) > 1:
            jumps = np.abs(np.diff([line[s] for s in starts]))
            found[f"{name}/same note again"] = np.mean(jumps == 0)
            found[f"{name}/big jumps"] = np.mean(jumps > 7)
            found[f"{name}/range"] = max(line.values()) - min(line.values())
        if name not in ("bass", "chords") and harmony:
            clashes = []
            for start, _, pitch in notes:
                under = {p % 12 for s, l, p in harmony if s <= start + 1 < s + l}
                if under:
                    clashes.append(pitch % 12 not in under and any((pitch - u) % 12 in (1, 11) for u in under))
            if clashes:
                found[f"{name}/clashes"] = np.mean(clashes)
    return {k: float(v) for k, v in found.items()}


def variety(parts: Parts, name: str = "bass") -> Dict[str, float]:
    """How much a part changes as it goes. Kept apart from measure(), so distances stay comparable with older runs."""
    bars = [[] for _ in range(8)]
    for start, length, pitch in next((notes for n, notes in parts if n == name), []):
        if start < 8 * BAR:  # a late note can round into bar 9
            bars[start // BAR].append((start % BAR, length, pitch))
    bars = [tuple(sorted(b)) for b in bars]
    played = [b for b in bars if b]
    if len(played) < 2:
        return {}
    return {f"{name}/bars that are new": float(np.mean([b not in played[:i] for i, b in enumerate(played) if i])),
            f"{name}/second half repeats": float(bars[:4] == bars[4:]),
            f"{name}/different notes": float(len({p % 12 for b in played for _, _, p in b}))}


def summarize(loops: Sequence[Dict[str, float]]) -> Dict[str, Tuple[float, float]]:
    """Mean and spread of every measurement."""
    names = [n for n in dict.fromkeys(k for loop in loops for k in loop)]
    values = {n: [loop[n] for loop in loops if n in loop] for n in names}
    return {n: (float(np.mean(v)), float(np.std(v))) for n, v in values.items()}


def distance(made: Dict[str, Tuple[float, float]], real: Dict[str, Tuple[float, float]]) -> float:
    """
    How far the averages are from your songs, in units of how much your songs vary.
    0 means the same on average.
    """
    shared = [n for n in real if n in made and real[n][1] > 0]
    return float(np.mean([abs(made[n][0] - real[n][0]) / real[n][1] for n in shared]))
