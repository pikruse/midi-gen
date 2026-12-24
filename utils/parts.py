"""
Tell the parts of a loop apart: bass, chords, lead, and any other melodic lines.

Notes are (start, length, pitch) with times in steps, 24 to the beat. That covers
1/32 notes and triplets.
"""
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

BEAT = 24
BAR = 4 * BEAT
Note = Tuple[int, int, int]

# A key here is a scale, so C major and A minor share one.
KEYS = ["C/Am", "Db/Bbm", "D/Bm", "Eb/Cm", "E/C#m", "F/Dm",
        "Gb/Ebm", "G/Em", "Ab/Fm", "A/F#m", "Bb/Gm", "B/G#m"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_IN_SCALE = np.isin(np.arange(12), MAJOR_SCALE).astype(float)
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class Parts(NamedTuple):
    bass: List[Note]
    chords: List[Note]
    lines: List[List[Note]]  # melodic lines, most prominent first. lines[0] is the lead


def detect_key(pitches: Sequence[int]) -> int:
    """Return the scale (index into KEYS) that fits the notes best."""
    counts = np.bincount(np.asarray(pitches) % 12, minlength=12) / len(pitches)
    scores = []
    for k in range(12):
        # Simple melodies fit several scales equally well, so typical key profiles break the tie.
        with np.errstate(invalid="ignore"):
            tie_break = max(np.corrcoef(counts, np.roll(_MAJOR_PROFILE, k))[0, 1],
                            np.corrcoef(counts, np.roll(_MINOR_PROFILE, k - 3))[0, 1])
        scores.append(30 * (counts @ np.roll(_IN_SCALE, k)) + np.nan_to_num(tie_break))
    return int(np.argmax(scores))


def in_key(notes: Sequence[Note], key: int) -> float:
    """Share of notes that belong to the scale."""
    return float(np.mean([(p - key) % 12 in MAJOR_SCALE for _, _, p in notes]))


### SPLITTING ONE PIANO ROLL ###
def _together(notes: Sequence[Note], tolerance: int = 2) -> List[List[Note]]:
    """Group notes that start at the same moment, give or take a strum."""
    groups = []
    for note in sorted(notes):
        if groups and note[0] - groups[-1][0][0] <= tolerance:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def _similar_length(a: float, b: float) -> bool:
    return abs(a - b) <= max(3, 0.2 * max(a, b))


def _split_bass(notes: List[Note]) -> List[Note]:
    """The bass is the lowest note sounding, sits clear of what's above it, and stays in its own register."""
    candidates = []
    for group in _together(notes):
        low = min(group, key=lambda n: n[2])
        around = [n for n in notes if n[0] <= low[0] + 2 and n[0] + n[1] > low[0] + 2 and n != low]
        if any(n[2] < low[2] for n in around):
            continue
        # An octave doubling doesn't count as "what's above it".
        gaps = [n[2] - low[2] for n in around if n[2] - low[2] != 12 or not _similar_length(n[1], low[1])]
        candidates.append((low, min(gaps, default=99)))

    clear = [n for n, gap in candidates if 5 <= gap < 99 and n[2] <= 60]
    if len(clear) < 2:  # nothing plays on top of it, so go by register alone
        clear = [n for n, _ in candidates if n[2] <= 52]
        if len(clear) < 2 or len(clear) < 0.6 * len(candidates):
            return []
    clear.sort(key=lambda n: n[2])
    lengths = np.cumsum([n[1] for n in clear])
    middle = clear[int(np.searchsorted(lengths, lengths[-1] / 2))][2]

    bass = {n for n, gap in candidates if n[2] <= min(60, middle + 9) and gap >= 3}
    if len(bass) < 2 or np.median([n[2] for n in bass]) > 57:
        return []
    for b in list(bass):
        bass.update(n for n in notes if n[2] == b[2] + 12 <= 55 and abs(n[0] - b[0]) <= 2 and _similar_length(n[1], b[1]))
    return sorted(bass)


def _split_chords(notes: List[Note]) -> Tuple[List[Note], List[Note]]:
    """Chords are stacks that start and end together. A top note that stands apart belongs to a melody."""
    groups = [sorted(g, key=lambda n: n[2]) for g in _together(notes)]

    def body_of(group):
        return [n for n in group if sum(_similar_length(n[1], m[1]) for m in group) >= len(group) / 2]

    stacks = [g for g in groups if len(g) >= 3]
    tops = []
    for body in filter(lambda b: len(b) >= 2, map(body_of, stacks)):
        apart = len(body) >= 3 and body[-1][2] - body[-2][2] >= 6
        tops.append(body[-2][2] if apart else body[-1][2])
    ceiling = np.percentile(tops, 75) + 2 if tops else None  # how high the chords usually reach

    chords = set()
    for group in groups:
        if len(group) < 2:
            continue
        top, rest = group[-1], group[:-1]
        apart = (top[2] - rest[-1][2] >= 6 or not _similar_length(top[1], np.median([n[1] for n in rest]))
                 or (ceiling is not None and top[2] > ceiling))
        body = rest if apart else group
        if len(body) >= 3 and (body[-1][2] - body[-2][2] >= 7
                               or not _similar_length(body[-1][1], np.median([n[1] for n in body[:-1]]))):
            body = body[:-1]  # a second melody note on top
        if len(body) >= 2:
            chords.update(body)
        elif ceiling is not None and len(group) == 2 and top[2] <= ceiling and _similar_length(top[1], body[0][1]):
            chords.update(group)
    if len(chords) < 4:
        return [], sorted(notes)

    # Lone notes in the chords' register, with another line above them, are broken-up chord tones.
    reach = np.percentile([n[2] for n in chords], 90)
    left = [n for n in notes if n not in chords]
    melody = []
    for n in left:
        covered = any(m[2] > n[2] + 2 and m[0] < n[0] + n[1] and m[0] + m[1] > n[0] for m in left)
        if n[2] <= reach and covered:
            chords.add(n)
        else:
            melody.append(n)
    return sorted(chords), sorted(melody)


def _crowding(notes: Sequence[Note]) -> Tuple[float, float]:
    """Share of notes that overlap one other note, and share that overlap two, for much of their length."""
    overlaps = np.array([sum(max(0, min(a[0] + a[1], b[0] + b[1]) - max(a[0], b[0])) for b in notes if b is not a) / a[1]
                         for a in notes])
    return float((overlaps > 0.3).mean()), float((overlaps > 1.3).mean())


def _fit_lines(notes: List[Note], k: int) -> List[List[Note]]:
    """Share notes out among k lines. Each line keeps to its own register and prefers small steps."""
    groups = [sorted(g, key=lambda n: -n[2]) for g in _together(notes)]
    pitches = np.array([n[2] for n in notes], dtype=float)
    centers = np.array([np.quantile(pitches, 1 - (i + 0.5) / k) for i in range(k)])
    owner: Dict[Note, int] = {}
    for _ in range(12):
        previous, owner, last = owner, {}, [None] * k
        for group in groups:
            # Match notes to lines from high to low without crossing, at the lowest total cost.
            n = len(group)
            cost = np.full((n + 1, k + 1), 1e9)
            cost[0, :] = 0
            step = {}
            for i in range(1, n + 1):
                note = group[i - 1]
                for j in range(k + 1):
                    best, move = cost[i - 1, j] + 22, "drop"
                    if j:
                        price = 0.8 * abs(note[2] - centers[j - 1])
                        if last[j - 1] is not None:
                            start, length, pitch = last[j - 1]
                            price += 0.5 * max(0, abs(note[2] - pitch) - 2) * (1 if note[0] - start < 6 * BEAT else 0.3)
                            price += 7 if start + length - note[0] > max(6, 0.3 * length) else 0
                        if cost[i - 1, j - 1] + price < best:
                            best, move = cost[i - 1, j - 1] + price, "take"
                        if cost[i, j - 1] < best:
                            best, move = cost[i, j - 1], "skip"
                    cost[i, j], step[i, j] = best, move
            i, j = n, k
            while i > 0:
                move = step[i, j]
                if move != "skip":
                    owner[group[i - 1]] = j - 1 if move == "take" else -1
                    if move == "take":
                        last[j - 1] = group[i - 1]
                    i -= 1
                if move != "drop":
                    j -= 1
        centers = np.array([np.mean([n[2] for n in owner if owner[n] == v] or [centers[v]]) for v in range(k)])
        if owner == previous:
            break
    lines = [[n for n in notes if owner[n] == v] for v in range(k)]
    lines = [line for line in lines if line]
    middles = [np.mean([n[2] for n in line]) for line in lines]
    for note in notes:
        if owner[note] == -1:
            lines[int(np.argmin([abs(m - note[2]) for m in middles]))].append(note)
    return [sorted(line) for line in lines]


def _split_lines(notes: List[Note]) -> List[List[Note]]:
    """Separate melodies, allowing more than one only in the two-bar blocks where they really overlap."""
    if len(notes) < 3:
        return [notes] if notes else []
    block = 2 * BAR
    by_block = defaultdict(list)
    for note in notes:
        by_block[note[0] // block].append(note)
    found = {}
    for b, part in by_block.items():
        two, three = _crowding(part)
        k = 1 if two < 0.3 or len(part) < 5 else 2 if three < 0.35 or len(part) < 9 else 3
        found[b] = _fit_lines(part, k) if k > 1 else [part]

    k = max(map(len, found.values()))
    if k == 1:
        return [sorted(notes)]

    def middle(line):
        return np.average([n[2] for n in line], weights=[n[1] for n in line])

    def shape(line):
        return {(n[0] % block // 3, n[2]) for n in line}

    # Blocks with every line present say where each one lives. The rest are matched to them.
    full = [lines for lines in found.values() if len(lines) == k]
    home = [np.mean([middle(lines[i]) for lines in full]) for i in range(k)]
    known = [set().union(*(shape(lines[i]) for lines in full)) for i in range(k)]
    out = [[] for _ in range(k)]
    for lines in found.values():
        def mismatch(slots):
            return sum(abs(middle(line) - home[s]) - 14 * len(shape(line) & known[s]) / len(shape(line))
                       for line, s in zip(lines, slots))
        for line, s in zip(lines, min(combinations(range(k), len(lines)), key=mismatch)):
            out[s] += line
    return [sorted(line) for line in out if line]


def prominence(line: Sequence[Note]) -> int:
    """How much of the loop a line carries: the bars it plays in, then how many notes it has."""
    return 12 * len({n[0] // BAR for n in line}) + min(len(line), 60)


def split_voices(notes: Sequence[Note]) -> Parts:
    """Split a piano roll that has everything in one track."""
    notes = sorted(set(notes))
    label = {n: "line" for n in notes}
    label.update({n: "bass" for n in _split_bass(notes)})
    label.update({n: "chords" for n in _split_chords([n for n in notes if label[n] != "bass"])[0]})

    # The same bar should be read the same way every time it comes back.
    for period in (2 * BAR, 4 * BAR):
        votes = defaultdict(Counter)
        for n in notes:
            votes[round(n[0] / 3) % (period // 3), n[2]][label[n]] += 1
        for n in notes:
            count = votes[round(n[0] / 3) % (period // 3), n[2]]
            winner, votes_for = count.most_common(1)[0]
            if votes_for > count[label[n]]:
                label[n] = winner

    named = {name: [n for n in notes if label[n] == name] for name in ("bass", "chords", "line")}
    for small, big in (("chords", "line"), ("line", "chords")):  # a few strays aren't a part
        if named[big] and 0 < len(named[small]) < max(4, 0.05 * len(notes)):
            named[big], named[small] = sorted(named[big] + named[small]), []

    lines = _split_lines(named["line"])
    big = [line for line in lines if len(line) >= max(4, 0.04 * len(notes))] or lines
    for line in lines:
        if line not in big:
            for n in line:
                min(big, key=lambda b: abs(np.mean([m[2] for m in b]) - n[2])).append(n)
    return Parts(named["bass"], named["chords"], sorted(map(sorted, big), key=prominence, reverse=True))


### PUTTING SEPARATE TRACKS TOGETHER ###
def _wrong_key(notes: Sequence[Note], key: int) -> bool:
    """True if the notes clearly belong to another key, as when a patch is transposed. A few outside notes are fine."""
    fit = in_key(notes, key)
    return fit < 0.9 and max(in_key(notes, k) for k in range(12)) >= fit + 0.12


def _median(notes: Sequence[Note]) -> float:
    return float(np.median([n[2] for n in notes]))


def _spots(notes: Sequence[Note]) -> set:
    """When each note name plays, ignoring octaves."""
    return {(round(n[0] / 3), n[2] % 12) for n in notes}


def _to_register(notes: List[Note], low: int, high: int) -> List[Note]:
    """Move a part by octaves until its middle is in range. Synth patches often play an octave off what's written."""
    middle, shift = _median(notes), 0
    while middle + shift < low:
        shift += 12
    while middle + shift > high:
        shift -= 12
    return [(s, l, p + shift) for s, l, p in notes]


def is_single_line(notes: Sequence[Note]) -> bool:
    return len(notes) <= 1.15 * len({n[0] for n in notes}) and _crowding(notes)[0] < 0.35


def assemble(tracks: Sequence[List[Note]], fix_octaves: bool = False) -> Tuple[Parts, int]:
    """
    Work out which track is what, splitting any that hold several parts. Layers that
    copy another track are dropped. Returns the parts and their key.

    fix_octaves: set for FL projects, where a part's octave depends on the synth patch.
    """
    key = detect_key([n[2] for t in tracks for n in t])
    kept: List[List[Note]] = []
    for track in sorted((t for t in tracks if not _wrong_key(t, key)), key=len, reverse=True):
        spots = _spots(track)
        if not any(len(spots & _spots(other)) >= 0.9 * len(spots) for other in kept):
            kept.append(track)

    basses, chords, lines = [], [], []  # basses and lines remember whether they had a track to themselves
    for track in kept:
        if len(kept) > 1 and is_single_line(track):
            lines.append((track, True))
            continue
        if fix_octaves and not 43 <= _median(track) <= 80:
            track = _to_register(track, 50, 73)
        parts = split_voices(track)
        if parts.bass:
            basses.append((parts.bass, False))
        if parts.chords:
            chords.append(parts.chords)
        lines += [(line, False) for line in parts.lines]
    chord = max(chords, key=len, default=[])

    def is_bass(line):
        """The lowest line, well under everything else."""
        others = [_median(other) for other, _ in lines if other is not line]
        middle, bars = _median(line), len({n[0] // BAR for n in line})
        under_chords = not chord or middle <= _median(chord) - 4
        return bars >= 3 and (middle <= 50 or (middle <= 60 and under_chords and all(middle <= o - 7 for o in others)))

    basses += [(line, own) for line, own in lines if own and is_bass(line)]
    bass = []
    if basses:
        bass, _ = max(basses, key=lambda b: (_median(b[0]) <= 52, b[1], prominence(b[0])))
        lines = [(line, own) for line, own in lines if line is not bass and _median(line) > 50]
        if fix_octaves:
            bass = _to_register(bass, 34, 51)
    if chord and fix_octaves:
        chord = _to_register(chord, 52, 71)

    distinct: List[List[Note]] = []
    for line, _ in sorted(lines, key=lambda x: prominence(x[0]), reverse=True):
        spots = _spots(line)
        if len(line) >= 4 and all(len(spots & _spots(d)) <= 0.75 * len(spots | _spots(d)) for d in distinct):
            distinct.append(line)
    return Parts(bass, chord, distinct), key
