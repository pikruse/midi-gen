"""
The language loops are written in, and the rules for writing it.

A loop is written one part at a time. Each part says how busy it is, then goes bar
by bar. A bar is one of three things:

  - a copy of the bar 1, 2 or 4 bars back,
  - a rest,
  - new: first its rhythm (one token per beat), then the pitches and length of each hit.

Everything is written in C major / A minor and moved to the real key afterwards, so
the model learns "the fifth", not "G in this song, D# in that one".
"""
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from utils.loops import BARS, PART_NAMES
from utils.parts import BAR, BEAT, KEYS, MAJOR_SCALE, Note

COPIES = (1, 2, 4)
BUSY_LEVELS = 4
PITCHES = range(24, 109)
BPMS = range(60, 221, 10)
N_RHYTHMS = 64
LENGTHS = (3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144, 168, 192, 240, 288, 336,
           384, 480, 576, 672, 768)
ODD_LENGTHS = {4, 8, 9, 16, 30, 42, 108}          # rounded to only when they're clearly closest
MOST_NOTES = {"bass": 2, "chords": 6}             # notes per hit. Melodic lines get one
MOST_COPIES = {"counter": 4, "accent": 4}         # how many of each part a loop may have. The rest get one

# What kind of token comes next
CONTROL, PART, BUSY, BAR_START, BEAT_RHYTHM, PITCH, STACK = range(7)
KINDS = ("control", "part", "busy", "bar", "rhythm", "pitch", "length")

GRID = 3                                          # steps per cell when tracking what's sounding
CELLS = BARS * BAR // GRID


class Slot(NamedTuple):
    """Everything known about the place the next token goes."""
    kind: int
    part: int            # 0 before the first part, then 1 + index into PART_NAMES
    bar: int
    step: int            # steps into the bar
    time: int            # steps into the loop
    harmony: int         # note names sounding in the bass and chords, one bit each
    melody: int          # note names sounding in the other melodic parts
    back1: int           # the token this part had in this spot 1, 2 and 4 bars ago
    back2: int
    back4: int
    bass: int            # what the bass, chords and lead are doing here: their rhythm in this
    chords: int          # beat when choosing rhythm, their sounding pitch when choosing notes
    lead: int
    previous: int        # the pitch this part played last


def to_c(key: int) -> int:
    """Semitones that move a key to C major / A minor by the shortest route."""
    return -key if key <= 6 else 12 - key


def busyness(notes: Sequence[Note]) -> float:
    """Hits per bar, counting only bars the part plays in."""
    hits = {s for s, _, _ in notes}
    return len(hits) / len({s // BAR for s in hits})


class Language:
    def __init__(self, rhythms: Sequence[Sequence[int]], busy_limits: Dict[str, Sequence[float]],
                 styles: Sequence[str] = (), producers: Sequence[str] = ()):
        self.rhythms = [tuple(r) for r in rhythms]
        self.busy_limits = {k: list(v) for k, v in busy_limits.items()}
        self.styles, self.producers = sorted(styles), sorted(producers)
        self.tokens = (["PAD", "BOS", "EOS"]
                       + [f"Part_{p}" for p in PART_NAMES]
                       + [f"Busy_{i + 1}" for i in range(BUSY_LEVELS)]
                       + [f"Copy_{c}" for c in COPIES] + ["Rest"]
                       + ["Beat_" + (".".join(map(str, r)) or "-") for r in self.rhythms]
                       + [f"Length_{l}" for l in LENGTHS]
                       + [f"Pitch_{p}" for p in PITCHES]
                       + [f"BPM_{b}" for b in BPMS] + [f"Key_{k}" for k in KEYS]
                       + [f"Producer_{p}" for p in self.producers] + [f"Style_{s}" for s in self.styles])
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.pad, self.bos, self.eos = 0, 1, 2
        self.part0, self.busy0, self.copy0, self.rest = (self.vocab[t] for t in ("Part_bass", "Busy_1", "Copy_1", "Rest"))
        self.beat0 = self.rest + 1
        self.length0 = self.vocab[f"Length_{LENGTHS[0]}"]
        self.pitch0 = self.vocab[f"Pitch_{PITCHES[0]}"]
        self.control0 = self.vocab[f"BPM_{BPMS[0]}"]
        self.empty_beat = self.beat0 + self.rhythms.index(())
        self._rhythm_id = {r: self.beat0 + i for i, r in enumerate(self.rhythms)}
        self._nearest: Dict[tuple, Tuple[int, dict]] = {}
        pitch_names = np.array(PITCHES) % 12
        self.pitches_in_key = np.zeros(len(self), dtype=bool)
        self.pitches_in_key[self.pitch0:self.pitch0 + len(PITCHES)] = np.isin(pitch_names, MAJOR_SCALE)

    @classmethod
    def from_loops(cls, loops, min_songs_per_tag: int = 5) -> "Language":
        """Learn the vocabulary of rhythms, busy levels, styles and producers from training loops."""
        rhythms, busy = Counter({(): 1}), {p: [] for p in PART_NAMES}
        tags = {"styles": {}, "producers": {}}
        for loop in loops:
            for name, notes in loop.named_parts():
                starts = {s for s, _, _ in notes}
                for beat in {s // BEAT for s in starts}:
                    rhythms[tuple(sorted(s % BEAT for s in starts if s // BEAT == beat))] += 1
                busy[name].append(busyness(notes))
            for kind, found in tags.items():
                for tag in getattr(loop, kind):
                    found.setdefault(tag, set()).add(loop.song)
        common = [r for r, _ in rhythms.most_common(N_RHYTHMS)]
        if () not in common:
            common[-1] = ()
        limits = {p: np.quantile(b, [0.25, 0.5, 0.75]).round(3).tolist() if b else [1, 2, 4] for p, b in busy.items()}
        keep = {kind: [t for t, songs in found.items() if len(songs) >= min_songs_per_tag] for kind, found in tags.items()}
        return cls(common, limits, keep["styles"], keep["producers"])

    def __len__(self) -> int:
        return len(self.tokens)

    def state(self) -> dict:
        return {"rhythms": [list(r) for r in self.rhythms], "busy_limits": self.busy_limits, "styles": self.styles,
                "producers": self.producers, "tokens": self.tokens}

    @classmethod
    def from_state(cls, state: dict) -> "Language":
        language = cls(state["rhythms"], state["busy_limits"], state["styles"], state["producers"])
        if language.tokens != state["tokens"]:
            raise RuntimeError("This checkpoint uses a different vocabulary. Retrain with this version of the code.")
        return language

    # --- what the model may know about tokens up front ---
    def traits(self) -> np.ndarray:
        """
        What tokens have in common: octave and note name for pitches, where the hits
        fall for rhythms, how long for lengths. Rare tokens borrow from similar ones.
        """
        rows = np.zeros((len(self), 12 + 8 + 1 + BEAT + 5 + 8))
        for i, p in enumerate(PITCHES):
            rows[self.pitch0 + i, p % 12] = rows[self.pitch0 + i, 12 + p // 12 - 2] = 1
            rows[self.pitch0 + i, 20] = (p - 66) / 24
        for i, rhythm in enumerate(self.rhythms):
            rows[self.beat0 + i, [21 + s for s in rhythm]] = 1
            rows[self.beat0 + i, 45 + min(4, len(rhythm))] = 1
        for i, length in enumerate(LENGTHS):
            place = np.log2(length / 3) / 8 * 7
            rows[self.length0 + i, 50 + int(place)] = 1 - place % 1
            rows[self.length0 + i, min(57, 51 + int(place))] += place % 1
        return rows

    def kinds_table(self) -> np.ndarray:
        """[kind of slot, token]: which tokens could ever go there."""
        ok = np.zeros((len(KINDS), len(self)), dtype=bool)
        ok[CONTROL] = True
        ok[PART, self.part0:self.busy0] = ok[PART, self.eos] = True
        ok[BUSY, self.busy0:self.copy0] = True
        ok[BAR_START, self.copy0:self.length0] = True
        ok[BEAT_RHYTHM, self.beat0:self.length0] = True
        ok[PITCH, self.pitch0:self.control0] = True
        ok[STACK, self.length0:self.control0] = True
        return ok

    # --- rounding music to the vocabulary ---
    def nearest_rhythm(self, starts: Tuple[int, ...]) -> Tuple[int, Dict[int, int]]:
        """The closest known rhythm for a beat, and where each start moves to."""
        if starts not in self._nearest:
            target = starts
            while True:
                fits = [r for r in self.rhythms if len(r) == len(target)]
                if fits:
                    break
                gaps = np.diff(target)  # no rhythm is this dense, so join the two closest hits
                i = int(np.argmin(gaps))
                target = target[:i + 1] + target[i + 2:]
            best = min(fits, key=lambda r: sum(abs(a - b) for a, b in zip(r, target)))
            moves = {s: best[int(np.argmin([abs(s - t) for t in target]))] for s in starts}
            self._nearest[starts] = self._rhythm_id[best], moves
        return self._nearest[starts]

    @staticmethod
    def nearest_length(steps: int) -> int:
        def distance(i):
            return abs(np.log(steps / LENGTHS[i])) + (0.1 if LENGTHS[i] in ODD_LENGTHS else 0)
        return min(range(len(LENGTHS)), key=distance)

    def busy_level(self, part: str, notes: Sequence[Note]) -> int:
        return int(np.searchsorted(self.busy_limits[part], busyness(notes), side="left"))

    # --- controls ---
    def control_tokens(self, producers=(), styles=(), bpm: Optional[float] = None, key: Optional[int] = None) -> List[int]:
        """Style and producer names the model doesn't know are skipped."""
        names = [f"Producer_{p}" for p in sorted(producers)] + [f"Style_{s}" for s in sorted(styles)]
        if bpm is not None:
            names.append(f"BPM_{int(np.clip(round(bpm / 10) * 10, BPMS[0], BPMS[-1]))}")
        if key is not None:
            names.append(f"Key_{KEYS[key]}")
        return [self.vocab[n] for n in names if n in self.vocab]

    # --- encoding ---
    def encode_part(self, part: str, notes: Sequence[Note], key: int) -> List[int]:
        """Tokens for one part, from its Part token to the end of bar 8."""
        most, shift = MOST_NOTES.get(part, 1), to_c(key)
        by_beat: Dict[int, Dict[int, list]] = {}
        for start, length, pitch in notes:
            if start < BARS * BAR:
                by_beat.setdefault(start // BEAT, {}).setdefault(start % BEAT, []).append((pitch + shift, length))
        bars = []
        for b in range(BARS):
            rhythm, hits = [], {}
            for beat in range(4):
                found = by_beat.get(4 * b + beat, {})
                token, moves = self.nearest_rhythm(tuple(sorted(found)))
                rhythm.append(token)
                for start, stack in found.items():
                    hits.setdefault(beat * BEAT + moves[start], []).extend(stack)
            tokens = list(rhythm)
            for start in sorted(hits):
                pitches = sorted({self._pitch_token(p) for p, _ in hits[start]})
                # A crowded chord loses inner notes first. A melody keeps its top note.
                pitches = pitches[-most:] if most == 1 else pitches[:1] + pitches[max(1, len(pitches) - most + 1):]
                length = self.length0 + self.nearest_length(int(np.median([l for _, l in hits[start]])))
                tokens += pitches + [length]
            bars.append(tokens if hits else [self.rest])
        out = [self.part0 + PART_NAMES.index(part), self.busy0 + self.busy_level(part, notes)]
        for b, tokens in enumerate(bars):
            same = [i for i, c in enumerate(COPIES) if b >= c and bars[b - c] == tokens and tokens != [self.rest]]
            out += [self.copy0 + same[0]] if same else tokens
        return out

    def _pitch_token(self, pitch: int) -> int:
        while pitch < PITCHES[0]:
            pitch += 12
        while pitch > PITCHES[-1]:
            pitch -= 12
        return self.pitch0 + pitch - PITCHES[0]


class Scribe:
    """
    Follows a loop as it's written, token by token. It knows what each spot needs,
    which tokens are legal there, and what's already playing. Training and generation
    both go through here, so the model sees the same picture in each.
    """

    def __init__(self, language: Language):
        self.lang = language
        self.kind, self.part, self.bar, self.beat = CONTROL, 0, 0, 0
        self.parts: List[Tuple[str, List[dict]]] = []           # (name, bars). A bar is {"rhythm": [...], "hits": {step: (pitches, length)}}
        self.names = np.zeros((len(PART_NAMES) + 1, CELLS), dtype=np.int16)   # note names sounding, per kind of part
        self.top = np.zeros((4, CELLS), dtype=np.int16)          # pitch token sounding in the bass, chords and lead
        self.rhythm_of: Dict[int, List[List[int]]] = {}         # rhythms of finished bars in the bass, chords and lead
        self.done = False

    # --- reading the situation ---
    @property
    def step(self) -> int:
        return self.beat * BEAT if self.kind in (BAR_START, BEAT_RHYTHM) else self.hits_left[0] if self.kind in (PITCH, STACK) else 0

    def slot(self) -> Slot:
        if self.kind in (CONTROL, PART, BUSY):
            return Slot(self.kind, self.part if self.kind == BUSY else 0, *[0] * (len(Slot._fields) - 2))
        step, part = self.step, self.part
        time = self.bar * BAR + step
        cell = time // GRID
        back = [self._back(c, step) for c in COPIES]
        around = [self._around(p, cell) if p != part else 0 for p in (1, 2, 3)]
        previous = self.stack[-1] if self.kind == STACK else self.previous
        return Slot(self.kind, part, self.bar, step, time, int(self.harmony[cell]), int(self.melody[cell]), *back, *around, previous)

    def _back(self, distance: int, step: int) -> int:
        """The token this part had in this spot some bars ago."""
        if self.bar < distance:
            return 0
        earlier = self.bars[self.bar - distance]
        if self.kind in (BAR_START, BEAT_RHYTHM):
            return earlier["rhythm"][self.beat] if earlier["rhythm"] else self.lang.rest
        hits = earlier["hits"]
        if step not in hits:
            before = [s for s in hits if s <= step]
            if not before or self.kind == STACK:
                return 0
            step = before[-1]
        pitches, length = hits[step]
        if self.kind == PITCH:
            return pitches[0]
        return next((p for p in pitches if p > self.stack[-1]), length)

    def _around(self, part: int, cell: int) -> int:
        """What another part is doing here."""
        if part not in self.rhythm_of:
            return 0
        if self.kind in (BAR_START, BEAT_RHYTHM):
            rhythm = self.rhythm_of[part][self.bar]
            return rhythm[self.beat] if rhythm else self.lang.rest
        return int(self.top[part, cell])

    def legal(self) -> np.ndarray:
        """Which tokens may come next."""
        lang, ok = self.lang, np.zeros(len(self.lang), dtype=bool)
        if self.kind in (CONTROL, PART):
            used = Counter(name for name, _ in self.parts)
            for i, name in enumerate(PART_NAMES):
                ok[lang.part0 + i] = used[name] < MOST_COPIES.get(name, 1)
            ok[lang.eos] = bool(self.parts)
        elif self.kind == BUSY:
            ok[lang.busy0:lang.busy0 + BUSY_LEVELS] = True
        elif self.kind == BAR_START:
            ok[lang.rest] = True
            for i, c in enumerate(COPIES):
                ok[lang.copy0 + i] = self.bar >= c and bool(self.bars[self.bar - c]["hits"])
            ok[lang.beat0:lang.length0] = True
        elif self.kind == BEAT_RHYTHM:
            ok[lang.beat0:lang.length0] = True
            if self.beat == 3 and all(r == lang.empty_beat for r in self.rhythm):
                ok[lang.empty_beat] = False  # a bar with nothing in it is written as a rest
        elif self.kind == PITCH:
            ok[lang.pitch0:lang.control0] = True
        else:
            ok[lang.length0:lang.pitch0] = True
            if len(self.stack) < MOST_NOTES.get(PART_NAMES[self.part - 1], 1):
                ok[self.stack[-1] + 1:lang.control0] = True
        return ok

    # --- writing ---
    def put(self, token: int):
        lang = self.lang
        if token == lang.eos:
            self.done = True
        elif self.kind == CONTROL and (token == lang.bos or token >= lang.control0):
            pass
        elif self.kind in (CONTROL, PART):
            self.kind, self.part, self.bar = BUSY, token - lang.part0 + 1, 0
            self.bars: List[dict] = []
            self.previous = 0
            self.parts.append((PART_NAMES[self.part - 1], self.bars))
            # What the finished parts are playing. The bass and chords hear each other but not themselves.
            self.harmony = self.names[1] | self.names[2] if self.part > 2 else self.names[3 - self.part].copy()
            self.melody = self.names[3] | self.names[4] | self.names[5]
        elif self.kind == BUSY:
            self.kind, self.beat = BAR_START, 0
        elif self.kind == BAR_START and token < lang.beat0:
            if token == lang.rest:
                self._finish_bar([], {})
            else:
                earlier = self.bars[self.bar - COPIES[token - lang.copy0]]
                self._finish_bar(earlier["rhythm"], earlier["hits"])
        elif self.kind in (BAR_START, BEAT_RHYTHM):
            self.rhythm = [token] if self.kind == BAR_START else self.rhythm + [token]
            self.kind, self.beat = BEAT_RHYTHM, self.beat + 1
            if self.beat == 4:
                self.hits_left = [b * BEAT + s for b, r in enumerate(self.rhythm) for s in lang.rhythms[r - lang.beat0]]
                self.hits, self.kind = {}, PITCH
                if not self.hits_left:
                    self._finish_bar([], {})
        elif self.kind == PITCH:
            self.stack, self.kind = [token], STACK
        elif token >= lang.pitch0:
            self.stack.append(token)
        else:
            self.hits[self.hits_left.pop(0)] = (self.stack, token)
            self.kind, self.previous = PITCH, self.stack[0]
            if not self.hits_left:
                self._finish_bar(self.rhythm, self.hits)

    def _finish_bar(self, rhythm: List[int], hits: dict):
        lang, part = self.lang, self.part
        self.bars.append({"rhythm": rhythm, "hits": hits})
        for step, (pitches, length) in hits.items():
            start = self.bar * BAR + step
            cells = slice(start // GRID, max(start // GRID + 1, (start + LENGTHS[length - lang.length0]) // GRID))
            bits = 0
            for p in pitches:
                bits |= 1 << (p - lang.pitch0 + PITCHES[0]) % 12
            self.names[part, cells] |= bits
            if part <= 3:
                self.top[part, cells] = pitches[0] if part == 1 else pitches[-1]
        if hits:
            self.previous = hits[max(hits)][0][0]
        if part <= 3:
            self.rhythm_of.setdefault(part, []).append(rhythm)
        self.bar, self.beat, self.kind = self.bar + 1, 0, BAR_START
        if self.bar == BARS:
            self.kind = PART

    def notes(self, key: int) -> List[Tuple[str, List[Note]]]:
        """Everything written so far, moved to the given key."""
        lang, shift, out = self.lang, to_c(key), []
        for name, bars in self.parts:
            notes = []
            for b, bar in enumerate(bars):
                for step, (pitches, length) in sorted(bar["hits"].items()):
                    start = b * BAR + step
                    length_steps = min(LENGTHS[length - lang.length0], BARS * BAR - start)  # so the loop closes cleanly
                    notes += [(start, length_steps, p - lang.pitch0 + PITCHES[0] - shift) for p in pitches]
            out.append((name, _no_overlaps(notes)))
        return out


def _no_overlaps(notes: List[Note]) -> List[Note]:
    """End a note when the same key is played again. Two copies of one key can't sound at once."""
    next_start: Dict[int, int] = {}
    out = []
    for start, length, pitch in sorted(notes, reverse=True):
        length = min(length, next_start.get(pitch, start + length) - start)
        next_start[pitch] = start
        out.append((start, length, pitch))
    return sorted(out)
