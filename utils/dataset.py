"""Load MIDI folders into songs, split them, and serve augmented training examples."""
import hashlib
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import symusic
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from utils.metadata import parse_filename
from utils.tokenizer import MidiTokenizer, detect_key

# gen1.mid, gen2.mid, ... look like this model's own output. Training on it feeds its mistakes back in.
DEFAULT_EXCLUDE = r"^gen[ _-]?\d+\.midi?$"
MIN_NOTES = 8


@dataclass
class Song:
    uid: str                # same notes (in any key) -> same uid
    name: str
    ids: np.ndarray         # music tokens only
    key: int                # index into tokenizer.KEYS
    bpm: Optional[float] = None
    styles: List[str] = field(default_factory=list)
    producers: List[str] = field(default_factory=list)


### LOADING ###
def _merge(tracks: Sequence[symusic.Track]) -> symusic.Track:
    """Combine tracks into one, dropping notes that two tracks play together."""
    merged, seen = symusic.Track(), set()
    for track in tracks:
        for note in track.notes:
            if (note.time, note.pitch) not in seen:
                seen.add((note.time, note.pitch))
                merged.notes.append(note)
    return merged


def _is_four_four(score: symusic.Score) -> bool:
    beats = [ts.numerator * 4 / ts.denominator for ts in score.time_signatures]
    return all(b == 2 or b % 4 == 0 for b in beats)  # 2/4 and 4/2 line up with 4/4 bars


_worker_tokenizer: Optional[MidiTokenizer] = None


def load_file(args: Tuple[str, str]) -> Tuple[List[Song], str]:
    """Load one (path, tracks) job. Returns its songs and why it was skipped, if it was."""
    global _worker_tokenizer
    if _worker_tokenizer is None:
        _worker_tokenizer = MidiTokenizer()
    path, tracks_mode = Path(args[0]), args[1]

    try:
        score = symusic.Score(path)
    except Exception:
        return [], "unreadable"
    if not _is_four_four(score):
        return [], "not in 4/4"

    pitched = [t for t in score.tracks if not t.is_drum and len(t.notes)]
    parts = pitched if tracks_mode == "split" else [_merge(pitched)]
    parts = [p for p in parts if len(p.notes) >= MIN_NOTES]
    if not parts:
        return [], "too few notes"

    meta = parse_filename(path.name)
    bpm = meta.bpm
    if bpm is None and len(score.tempos):
        # FL Studio writes 140 when the project tempo was never set, so 140 alone tells us nothing.
        midi_bpm = score.tempos[0].qpm
        bpm = None if round(midi_bpm) == 140 else midi_bpm

    songs, tpq = [], score.ticks_per_quarter
    for part in parts:
        start = min(n.time for n in part.notes) // (4 * tpq) * (4 * tpq)  # drop empty bars at the start
        if start:
            part = part.shift_time(-start)
        notes = sorted({(round(n.time * 4 / tpq), n.pitch) for n in part.notes})
        t0, p0 = notes[0][0], min(p for _, p in notes)
        uid = hashlib.md5(str([(t - t0, p - p0) for t, p in notes]).encode()).hexdigest()
        ids = _worker_tokenizer.encode_track(part, tpq)
        pitches = _worker_tokenizer.pitches(ids)
        if len(pitches) >= MIN_NOTES:
            songs.append(Song(uid, path.name, ids, detect_key(pitches), bpm, meta.styles, meta.producers))
    return songs, "" if songs else "too few notes"


def find_midis(paths: Iterable[str]) -> List[Path]:
    files = set()
    for path in map(lambda p: Path(p).expanduser(), paths):
        if not path.exists():
            raise FileNotFoundError(f"No such file or folder: {path}")
        candidates = path.rglob("*") if path.is_dir() else [path]
        files.update(f for f in candidates if f.suffix.lower() in (".mid", ".midi") and not f.name.startswith("."))
    return sorted(files)


def load_songs(paths: Sequence[str], tracks: str = "merge", exclude: str = DEFAULT_EXCLUDE,
               only_stems: Optional[set] = None, workers: int = 0) -> List[Song]:
    """
    Load songs from folders (searched recursively), single MIDIs, or .npz files made by prepare.py.

    tracks: "merge" plays all melodic tracks together as one song. "split" makes each track its own song.
    """
    cached = [p for p in paths if str(p).endswith(".npz")]
    songs = [song for p in cached for song in load_cache(p)]

    files = find_midis([p for p in paths if p not in cached])
    skipped = Counter()
    kept = []
    for f in files:
        if exclude and re.search(exclude, f.name, re.IGNORECASE):
            skipped["excluded by name"] += 1
        elif only_stems is None or f.stem in only_stems:
            kept.append(f)

    jobs = [(str(f), tracks) for f in kept]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(tqdm(pool.map(load_file, jobs, chunksize=64), total=len(jobs), desc="Loading"))
    else:
        results = [load_file(job) for job in jobs]
    for new_songs, reason in results:
        songs += new_songs
        if reason:
            skipped[reason] += 1

    unique = dedupe(songs)
    if files:
        print(f"Found {len(files)} MIDI files")
    if cached:
        print(f"Read {', '.join(map(str, cached))}")
    for reason, n in skipped.most_common():
        print(f"  skipped {n}: {reason}")
    print(f"  removed {len(songs) - len(unique)} duplicates -> {len(unique)} unique songs")
    return unique


def dedupe(songs: Iterable[Song]) -> List[Song]:
    """Keep one copy of each song, combining what the copies' filenames say."""
    unique: Dict[str, Song] = {}
    for song in songs:
        first = unique.setdefault(song.uid, song)
        if first is not song:
            first.bpm = first.bpm if first.bpm is not None else song.bpm
            first.styles = sorted({*first.styles, *song.styles})
            first.producers = sorted({*first.producers, *song.producers})
    return list(unique.values())


def save_cache(songs: Sequence[Song], path: str):
    meta = [[s.uid, s.name, s.key, s.bpm, s.styles, s.producers] for s in songs]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.concatenate([s.ids for s in songs]),
        lengths=np.array([len(s.ids) for s in songs]),
        meta=np.array(json.dumps(meta)),
        tokens=np.array(json.dumps(MidiTokenizer().tokens)),
    )


def load_cache(path: str) -> List[Song]:
    with np.load(Path(path).expanduser()) as data:
        if json.loads(str(data["tokens"])) != MidiTokenizer().tokens:
            raise RuntimeError(f"{path} was made with a different token vocabulary. Run prepare.py again.")
        ids = np.split(data["ids"], np.cumsum(data["lengths"])[:-1])
        meta = json.loads(str(data["meta"]))
    return [Song(uid, name, x, key, bpm, styles, producers)
            for x, (uid, name, key, bpm, styles, producers) in zip(ids, meta)]


### SPLITTING ###
def split_songs(songs: Sequence[Song], val_percent: float = 10) -> Tuple[List[Song], List[Song]]:
    """
    Hold out songs by hashing their notes, not by shuffling. A song stays on the
    same side as the collection grows, so losses stay comparable between runs.
    """
    train, val = [], []
    for song in songs:
        held_out = int(song.uid[:8], 16) % 10_000 < val_percent * 100
        (val if held_out else train).append(song)
    return train, val


def common_values(songs: Sequence[Song], attribute: str, min_count: int) -> List[str]:
    """Styles or producers with enough songs to learn from."""
    counts = Counter(value for song in songs for value in getattr(song, attribute))
    return [value for value, n in counts.items() if n >= min_count]


### DATASET ###
class MidiDataset(Dataset):
    """
    Serves (input, target) pairs. With train=True each song comes back in a random
    key with some controls dropped, so the model can't tie a song to one key and
    still works when you leave controls out.
    """

    def __init__(self, songs: Sequence[Song], tokenizer: MidiTokenizer, max_seq_len: int = 1024,
                 train: bool = True, transpose: int = 6, control_dropout: float = 0.2):
        self.songs, self.tokenizer, self.max_seq_len = list(songs), tokenizer, max_seq_len
        self.train, self.max_transpose, self.control_dropout = train, transpose, control_dropout
        self.lengths = [min(len(s.ids) + 6, max_seq_len) for s in self.songs]

    def __len__(self) -> int:
        return len(self.songs)

    def _window(self, ids: np.ndarray, budget: int) -> Tuple[np.ndarray, bool]:
        """Fit a song into budget tokens, starting on a bar line. Also returns whether it reaches the end."""
        if len(ids) <= budget:
            return ids, True
        bars = np.flatnonzero(ids == self.tokenizer.bar_id)
        start = int(random.choice(bars)) if self.train else 0
        window = ids[start:start + budget]
        return window, start + len(window) == len(ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        song, tok = self.songs[idx], self.tokenizer
        ids, key = song.ids, song.key
        controls = dict(producers=song.producers, styles=song.styles, bpm=song.bpm, key=key)

        if self.train:
            if self.max_transpose:
                pitches = tok.pitches(ids)
                low = max(-self.max_transpose, tok.remi.config.pitch_range[0] - int(pitches.min()))
                high = min(self.max_transpose - 1, tok.remi.config.pitch_range[1] - 1 - int(pitches.max()))
                shift = random.randint(low, high) if low <= high else 0
                ids, controls["key"] = tok.transpose(ids, shift), (key + shift) % 12
            controls = {k: v for k, v in controls.items() if random.random() >= self.control_dropout}

        prefix = [tok.bos_id] + tok.control_ids(**controls)
        music, complete = self._window(ids, self.max_seq_len - len(prefix))
        # Only a real ending gets EOS. A cut-off song must not teach the model to stop mid-phrase.
        sequence = torch.tensor(prefix + music.tolist() + ([tok.eos_id] if complete else []), dtype=torch.long)

        inputs, targets = sequence[:-1], sequence[1:].clone()
        targets[:len(prefix) - 1] = tok.pad_id  # controls are given, not predicted
        return inputs, targets


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest example. pad_id is 0 and the loss ignores it."""
    inputs, targets = zip(*batch)
    return pad_sequence(inputs, batch_first=True), pad_sequence(targets, batch_first=True)


class BucketBatchSampler(Sampler):
    """Batches songs of similar length together, which avoids spending half the compute on padding."""

    def __init__(self, lengths: Sequence[int], batch_size: int):
        self.lengths, self.batch_size = lengths, batch_size

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)

    def __iter__(self):
        order = random.sample(range(len(self.lengths)), len(self.lengths))
        chunk = self.batch_size * 16
        order = [i for c in range(0, len(order), chunk)
                 for i in sorted(order[c:c + chunk], key=self.lengths.__getitem__)]
        batches = [order[b:b + self.batch_size] for b in range(0, len(order), self.batch_size)]
        random.shuffle(batches)
        return iter(batches)
