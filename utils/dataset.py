"""Serve loops as training examples."""
import random
from collections import defaultdict
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from utils.language import MOST_COPIES, PART, Language, Scribe, Slot
from utils.loops import Loop


class LoopDataset(Dataset):
    """
    Serves (tokens, slots, targets). With train=True the parts sometimes come in a
    random order, so the model can write any part around any others, and some
    controls are dropped, so it still works when you leave them out.
    """

    def __init__(self, loops: Sequence[Loop], language: Language, train: bool = True, shuffle_parts: float = 0.5,
                 control_dropout: float = 0.2):
        self.loops, self.language, self.train = list(loops), language, train
        self.shuffle_parts, self.control_dropout = shuffle_parts, control_dropout
        self.lengths = [40 + int(1.3 * len(loop.notes())) for loop in self.loops]  # rough, for batching

    def __len__(self) -> int:
        return len(self.loops)

    def __getitem__(self, i: int):
        loop, lang = self.loops[i], self.language
        parts = loop.named_parts()
        shuffled = self.train and random.random() < self.shuffle_parts
        if self.train:  # projects can have a dozen lines. Take a few at a time
            extra = [p for p in parts if p[0] in MOST_COPIES]
            keep = random.sample(extra, min(len(extra), random.choice((2, 3, 3, 4))))
            parts = [p for p in parts if p[0] not in MOST_COPIES or p in keep]
        if shuffled:
            random.shuffle(parts)

        controls = dict(producers=loop.producers, styles=loop.styles, bpm=loop.bpm, key=loop.key)
        if self.train:
            controls = {k: v for k, v in controls.items() if random.random() >= self.control_dropout}
        prefix = [lang.bos] + lang.control_tokens(**controls)
        used = defaultdict(int)
        music = []
        for name, notes in parts:
            if used[name] < MOST_COPIES.get(name, 1):
                music += lang.encode_part(name, notes, loop.key)
                used[name] += 1
        tokens = prefix + music + [lang.eos]

        scribe, slots = Scribe(lang), []
        for token in tokens[:-1]:
            scribe.put(token)
            slots.append(scribe.slot())
        slots = np.array(slots, dtype=np.int64)
        targets = np.array(tokens[1:], dtype=np.int64)
        targets[:len(prefix) - 1] = lang.pad  # controls are given, not predicted
        slots[len(prefix) - 1, 0] = PART
        if shuffled or loop.source == "pop":
            targets[slots[:, 0] == PART] = lang.pad  # a random order, or a few parts of many, says nothing about what comes next
        return torch.tensor(tokens[:-1]), torch.from_numpy(slots), torch.from_numpy(targets)


def collate(batch):
    """
    Pad on the right with 0, which the loss ignores. Lengths go up in steps of 64, because on a Mac
    PyTorch builds a GPU program for every new length and keeps them all: 6 GB after four epochs.
    """
    tokens, slots, targets = (pad_sequence(list(x), batch_first=True) for x in zip(*batch))
    extra = -tokens.size(1) % 64
    return F.pad(tokens, (0, extra)), F.pad(slots, (0, 0, 0, extra)), F.pad(targets, (0, extra))


class SongSampler(Sampler):
    """
    Batches of similar length. Each pass takes a few loops from every song, so one
    with 30 saved versions doesn't drown out the rest. Famous songs give one each.
    """

    def __init__(self, dataset: LoopDataset, batch_size: int, per_song: int = 3):
        self.lengths, self.batch_size = dataset.lengths, batch_size
        self.songs, self.take = defaultdict(list), {}
        for i, loop in enumerate(dataset.loops):
            self.songs[loop.song].append(i)
            self.take[loop.song] = 1 if loop.source == "pop" else per_song
        self.n = sum(min(len(v), self.take[song]) for song, v in self.songs.items())

    def __len__(self) -> int:
        return -(-self.n // self.batch_size)

    def __iter__(self):
        order = [i for song, v in self.songs.items() for i in random.sample(v, min(len(v), self.take[song]))]
        random.shuffle(order)
        chunk = self.batch_size * 16
        order = [i for c in range(0, len(order), chunk) for i in sorted(order[c:c + chunk], key=self.lengths.__getitem__)]
        batches: List[List[int]] = [order[b:b + self.batch_size] for b in range(0, len(order), self.batch_size)]
        random.shuffle(batches)
        return iter(batches)
