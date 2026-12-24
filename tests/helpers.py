"""Small loops and files to test with."""
import random
import struct

import symusic

from utils.loops import Loop
from utils.parts import BAR, BEAT

EIGHTH, SIXTEENTH = BEAT // 2, BEAT // 4


def example_parts(seed=0, shift=0):
    """An 8-bar loop in C minor (plus shift) with a clear bass, chords, lead and a line that enters halfway."""
    rng = random.Random(seed)
    roots = [rng.choice([36, 41, 43, 44]) for _ in range(2)]
    bass, chords, lead, counter = [], [], [], []
    tune = [rng.choice([72, 74, 75, 77, 79]) for _ in range(8)]
    high = [rng.choice([87, 89, 91, 92]) for _ in range(4)]
    for bar in range(8):
        root, at = roots[bar % 2], bar * BAR
        bass += [(at, 3 * EIGHTH, root), (at + 3 * EIGHTH, 5 * EIGHTH, root)]
        for hit in (1, 3, 5, 7):
            low = root + (24 if root < 40 else 12)
            chords += [(at + hit * EIGHTH, SIXTEENTH, low + i) for i in ((0, 4, 7) if root == 44 else (0, 3, 7))]
        lead += [(at + i * EIGHTH * 2, EIGHTH, tune[(bar % 2) * 4 + i]) for i in range(4)]
        if bar >= 4:
            counter += [(at + EIGHTH + i * BEAT, BEAT, high[i]) for i in range(4) if (bar, i) != (7, 3)]
    def up(notes):
        return [(s, l, p + shift) for s, l, p in notes]
    return {"bass": up(bass), "chords": up(chords), "lead": up(lead), "counter": up(counter)}


def example_loop(seed=0, shift=0, **kwargs):
    p = example_parts(seed, shift)
    details = dict(bass=p["bass"], chords=p["chords"], lines=[p["lead"], p["counter"]], name=f"loop {seed}", source="midi", path=f"{seed}.mid", song=seed, bpm=150, styles=["glo"], producers=["prod_pk"])
    return Loop(key=(3 + shift) % 12, **{**details, **kwargs})


def write_midi(path, *tracks, bpm=150, time_signature=(4, 4), drums=None):
    score = symusic.Score(96)
    score.tempos.append(symusic.Tempo(0, bpm))
    score.time_signatures.append(symusic.TimeSignature(0, *time_signature))
    for i, notes in enumerate(list(tracks) + ([drums] if drums else [])):
        track = symusic.Track(is_drum=i >= len(tracks))
        for s, l, p in notes:
            track.notes.append(symusic.Note(s * 4, l * 4, p, 100))
        score.tracks.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(path)


def make_flp(channels, clips, tempo=150):
    """
    A minimal .flp. channels: [(name, kind, notes)], one pattern each, numbered from 1.
    clips: [(pattern, start bar, length in bars, muted)].
    """
    body = bytearray()

    def event(number, value):
        body.append(number)
        if number < 192:
            body.extend(int(value).to_bytes(1 if number < 64 else 2 if number < 128 else 4, "little"))
        else:
            size = len(value)
            while True:
                body.append(size & 0x7F | (0x80 if size > 0x7F else 0))
                size >>= 7
                if not size:
                    break
            body.extend(value)

    event(156, tempo * 1000)
    for i, (name, kind, notes) in enumerate(channels):
        event(65, i + 1)
        event(224, b"".join(struct.pack("<IHHIHHBBBBBBBB", s * 4, 0, i, l * 4, p, 0, 120, 0, 64, 0, 64, 100, 128, 128)
                            for s, l, p in notes))
    for i, (name, kind, _) in enumerate(channels):
        event(64, i)
        event(21, kind)
        event(203, (name + "\0").encode("utf-16-le"))
    event(99, 0)
    if clips:
        event(233, b"".join(struct.pack("<IHHIHHHHIIii", bar * 384, 20480, 20480 + pattern, bars * 384, 400 - i, 0, 120,
                                        0x2040 if muted else 0x40, 0, 0, -1, -1)[:32]
                            for i, (pattern, bar, bars, muted) in enumerate(clips)))
    event(100, 0)
    return b"FLhd" + struct.pack("<IHHH", 6, 0, len(channels), 96) + b"FLdt" + struct.pack("<I", len(body)) + bytes(body)
