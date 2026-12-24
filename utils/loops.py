"""Turn MIDI files and FL Studio projects into 8-bar loops with their parts labelled."""
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import symusic

from utils.flp import Project, find_projects, is_melodic, read_project
from utils.metadata import parse_filename, parse_title
from utils.parts import BAR, BEAT, Note, assemble, detect_key, in_key

BARS = 8
LOOP = BARS * BAR
MIN_NOTES = 12
PART_NAMES = ("bass", "chords", "lead", "counter", "accent")
FL_DEFAULT_TEMPO = 140  # FL writes this when the tempo was never set, so on its own it tells us nothing


@dataclass
class Loop:
    name: str
    source: str                          # "midi", "flp" or "pop"
    path: str
    key: int
    bass: List[Note]
    chords: List[Note]
    lines: List[List[Note]]              # melodic lines, the lead first
    bpm: Optional[float] = None
    styles: List[str] = field(default_factory=list)
    producers: List[str] = field(default_factory=list)
    uid: str = ""
    song: int = -1                       # versions of the same song share a number
    held_out: bool = False

    def notes(self) -> List[Note]:
        return sorted(self.bass + self.chords + [n for line in self.lines for n in line])

    def named_parts(self) -> List[Tuple[str, List[Note]]]:
        """Parts as (name, notes) in writing order. Lines after the lead are counters, or accents if they're sparse."""
        parts = [("bass", self.bass), ("chords", self.chords)]
        parts += [("lead" if i == 0 else line_name(line), line) for i, line in enumerate(self.lines)]
        parts.sort(key=lambda p: PART_NAMES.index(p[0]))
        return [(name, notes) for name, notes in parts if notes]


def line_name(line: Sequence[Note]) -> str:
    return "accent" if len(line) <= 10 or len({n[0] // BAR for n in line}) <= 2 else "counter"


### READING FILES ###
def _content_id(notes: Iterable[Note]) -> str:
    """The same notes give the same id in any key and wherever they start."""
    spots = sorted({(round(s / 6), p) for s, _, p in notes})
    start, low = spots[0][0], min(p for _, p in spots)
    return hashlib.md5(str([(s - start, p - low) for s, p in spots]).encode()).hexdigest()


def _fill(tracks: List[List[Note]]) -> List[List[Note]]:
    """Repeat 4-bar loops so every loop is 8 bars long."""
    if max(n[0] for t in tracks for n in t) < LOOP // 2:
        return [t + [(s + LOOP // 2, l, p) for s, l, p in t] for t in tracks]
    return tracks


def _make_loop(tracks: List[List[Note]], path: str, source: str, bpm: Optional[float], uid: str = "") -> Optional[Loop]:
    tracks = [sorted(set(t)) for t in tracks if len(t) >= 2]
    if not tracks:
        return None
    parts, key = assemble(_fill(tracks), fix_octaves=source == "flp")
    if len(parts.bass) + len(parts.chords) + sum(map(len, parts.lines)) < MIN_NOTES or not (parts.chords or parts.lines):
        return None
    file = path.split(".zip/")[0] + (".zip" if ".zip/" in path else "")
    meta = parse_filename(Path(file).name)
    if bpm is None or round(bpm) == FL_DEFAULT_TEMPO:
        bpm = meta.bpm or (bpm if source == "flp" else None)
    loop = Loop(Path(file).stem.strip(), source, path, key, *parts, bpm=meta.bpm if source == "midi" and meta.bpm else bpm,
                styles=meta.styles, producers=meta.producers or (["prod_pk"] if source == "flp" else []))
    loop.uid = uid or _content_id(loop.notes())
    return loop


def _is_four_four(score) -> bool:
    beats = [ts.numerator * 4 / ts.denominator for ts in score.time_signatures]
    return all(b == 2 or b % 4 == 0 for b in beats)  # 2/4 and 4/2 line up with 4/4 bars


def read_midi_tracks(path: str) -> Tuple[List[List[Note]], Optional[float]]:
    """Melodic tracks in steps, starting at the first bar with a note, plus the tempo."""
    score = symusic.Score(str(path))
    if not _is_four_four(score):
        raise ValueError("not in 4/4")
    unit = score.ticks_per_quarter / BEAT
    tracks = [[(round(n.time / unit), max(1, round(n.duration / unit)), n.pitch) for n in t.notes]
              for t in score.tracks if not t.is_drum and len(t.notes)]
    if not tracks:
        raise ValueError("no melodic notes")
    first = min(n[0] for t in tracks for n in t) // BAR * BAR
    return [[(s - first, l, p) for s, l, p in t] for t in tracks], score.tempos[0].qpm if len(score.tempos) else None


def loops_from_midi(path: str) -> List[Loop]:
    tracks, bpm = read_midi_tracks(path)
    everything = [n for t in tracks for n in t]
    bars = max(n[0] for n in everything) // BAR + 1
    uid, loops = _content_id(everything), []
    for w in range(max(1, (bars + 3) // BARS)):  # longer files become several loops, unless only a bar or two is left over
        window = [[(s - w * LOOP, l, p) for s, l, p in t if w * LOOP <= s < (w + 1) * LOOP] for t in tracks]
        loop = _make_loop(window, str(path), "midi", bpm, uid)
        if loop:
            loops.append(loop)
    return loops


def _sections(project: Project) -> List[Dict[int, List[Note]]]:
    """Every distinct 8 bars of the arrangement, as notes per melodic channel."""
    pitches = defaultdict(list)
    for pattern in project.patterns.values():
        for channel, notes in pattern.items():
            pitches[channel] += [n[2] for n in notes]
    melodic = {c for c, p in pitches.items() if c in project.channels and is_melodic(project.channels[c], p)}

    def steps(beats):
        return round(beats * BEAT)

    patterns = {i: {c: notes for c, notes in p.items() if c in melodic} for i, p in project.patterns.items()}
    patterns = {i: p for i, p in patterns.items() if p}
    clips = [c for c in project.clips if c.pattern in patterns]
    if not clips:  # never arranged. Patterns that hold one channel each belong together
        loose = [{c: [(steps(s), max(1, steps(l)), p) for s, l, p in notes if s < BARS * 4] for c, notes in pattern.items()}
                 for pattern in patterns.values()]
        if len(loose) > 1 and all(len(p) == 1 for p in loose):
            together = {}
            for pattern in loose:
                for channel, notes in pattern.items():
                    together.setdefault(channel, notes)
            return [together]
        return loose

    ends = {i: max(s + l for notes in p.values() for s, l, _ in notes) for i, p in patterns.items()}
    # Phrases of 3+ bars mark where sections start. Short fills don't.
    starts = sorted({round(c.start, 3) for c in clips if ends[c.pattern] > 12 and c.offset < 1e-3})
    sections = []
    for start in starts:
        section = defaultdict(set)
        for clip in clips:
            shift = clip.start - clip.offset - start
            for channel, notes in patterns[clip.pattern].items():
                for s, l, p in notes:
                    if clip.offset - 1e-6 <= s < clip.offset + clip.length - 1e-6 and -1e-6 <= s + shift < BARS * 4 - 1e-6:
                        l = min(l, clip.offset + clip.length - s)  # the clip's edge cuts notes off
                        section[channel].add((steps(s + shift), max(1, steps(l)), p))
        sections.append({c: sorted(notes) for c, notes in section.items()})
    return sections


def _outline(notes: Sequence[Note]) -> frozenset:
    """Layers that double a part in another octave have the same outline."""
    low = min(n[2] for n in notes)
    return frozenset((round(s / 3), p - low) for s, _, p in notes)


def loops_from_project(project: Project) -> List[Loop]:
    loops, covered = [], set()
    sections = [{c: n for c, n in s.items() if len(n) >= 2} for s in _sections(project)]
    for section in sorted(sections, key=lambda s: sum(map(len, s.values())), reverse=True):
        distinct = {}
        for notes in section.values():
            distinct.setdefault(_outline(notes), notes)
        if not distinct.keys() - covered:
            continue  # fuller sections already have all of this
        covered |= distinct.keys()
        loop = _make_loop(list(distinct.values()), project.path, "flp", project.tempo)
        if loop:
            loops.append(loop)
    return loops


### GROUPING VERSIONS OF THE SAME SONG ###
def _phrases(loop: Loop) -> set:
    """Short runs of rhythm and intervals. They look the same in any key and anywhere in the loop."""
    found = set()
    for notes, size in [(loop.bass, 4), (loop.chords, 3)] + [(line, 5) for line in loop.lines]:
        events = defaultdict(list)
        for s, _, p in notes:
            events[round(s / 3)].append(p)
        times = sorted(events)
        for i in range(len(times) - size + 1):
            run = times[i:i + size]
            base = min(events[run[0]])
            if len({p % 12 for t in run for p in events[t]}) < 3:
                continue  # one or two repeated notes could be anyone's
            found.add((size, run[0] % 32) + tuple((t - run[0], tuple(sorted({(p - base) % 12 for p in events[t]}))) for t in run))
    return found


def group_versions(loops: List[Loop]):
    """Number the songs, so an export, its project and its autosaves all count as one."""
    parent = list(range(len(loops)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    phrases = [_phrases(loop) for loop in loops]
    where = defaultdict(list)
    for i, found in enumerate(phrases):
        for phrase in found:
            where[phrase].append(i)
    shared = Counter()
    for owners in where.values():
        if len(owners) <= 60:  # more than that and it's a cliche, not a fingerprint
            shared.update((a, b) for x, a in enumerate(owners) for b in owners[x + 1:])
    for (a, b), n in shared.items():
        if n >= 6 and n >= 0.33 * min(len(phrases[a]), len(phrases[b])):
            parent[root(a)] = root(b)
    seen = {}  # sections of one file, and files with the same title, belong together too
    for i, loop in enumerate(loops):
        for clue in filter(None, (("file", loop.path), ("title", t) if (t := parse_title(loop.name)) else None)):
            parent[root(i)] = root(seen.setdefault(clue, i))
    for i, loop in enumerate(loops):
        loop.song = root(i)


def hold_out(loops: List[Loop], percent: float = 10):
    """
    Keep some songs out of training, chosen by hashing their notes. A song stays on
    its side of the split as the collection grows, and so do all its versions.
    """
    songs = defaultdict(list)
    for loop in loops:
        songs[loop.song].append(loop)
    for versions in songs.values():
        exports = [l for l in versions if l.source == "midi"] or [max(versions, key=lambda l: len(l.notes()))]
        held = any(int(l.uid[:8], 16) % 10_000 < percent * 100 for l in exports)
        styles = sorted({s for l in versions for s in l.styles})
        producers = sorted({p for l in versions for p in l.producers})
        for loop in versions:
            loop.held_out, loop.styles, loop.producers = held, styles, producers


# Whole words only: "what" isn't a hat, and a drumkit can have melodies in it.
NOT_MELODIC = re.compile(r"(?<![a-z])(drums?(?![ _-]?kit)|(hi[ -]?)?hats?|hh\d*|kicks?|snares?|claps?|percs?|percussion|rims?|808s?|scales?)(?![a-z0-9])",
                         re.IGNORECASE)


def only_others(loops: List[Loop], yours: List[Loop]) -> List[Loop]:
    """
    Other people's loops worth learning from. Drum patterns and loops that wander out of key are
    left out, and so is anything that's also one of your songs, or held-out songs would leak into training.
    """
    loops = [l for l in loops if not NOT_MELODIC.search(l.path) and in_key(l.notes(), l.key) >= 0.9
             and len({p % 12 for _, _, p in l.notes()}) >= 4]
    together = [replace(l) for l in yours + loops]
    group_versions(together)
    taken = {l.song for l in together[:len(yours)]}
    return [replace(l, producers=[p for p in l.producers if p != "prod_pk"])  # FL projects get this tag unless their name says otherwise
            for l in together[len(yours):] if l.song not in taken]


### BASSLINES FROM FAMOUS SONGS ###
def has_varied_bass(loop: Loop) -> bool:
    """
    True for stretches of a song worth learning a bassline from. The bass moves, leans minor like my songs,
    and changes in the second half while staying the same bassline.
    """
    if not loop.bass or not loop.chords or in_key(loop.notes(), loop.key) < 0.95:
        return False
    line, time_on = {}, Counter()
    for start, length, pitch in loop.bass:
        line[start] = min(pitch, line.get(start, pitch))
        time_on[(pitch - loop.key) % 12] += length
    starts, bars = sorted(line), {s // BAR for s in line}
    first, second = ({(round(s % (LOOP // 2) / 6), p) for s, _, p in loop.bass if (s >= LOOP // 2) == late} for late in (False, True))
    return (len(bars) >= 7 and 1.5 <= len(starts) / len(bars) <= 8
            and np.mean([line[a] == line[b] for a, b in zip(starts, starts[1:])]) < 0.5
            and time_on[9] > time_on[0]  # more time on A than C, with everything moved to C major / A minor
            and 0.3 <= len(first & second) / len(first | second) < 1)


def as_pop(loop: Loop) -> Loop:
    """Just the bass, chords and lead. The strings and guitars around them aren't what we're after."""
    return replace(loop, source="pop", lines=loop.lines[:1])


### LOADING FOLDERS, SAVING AND EXPORTING ###
def collect(paths: Sequence[str], exclude: Optional[str] = None, val_percent: float = 10,
            only: Optional[Callable[[Loop], bool]] = None) -> List[Loop]:
    """Every loop in these folders' MIDI files and FL projects, or only those that pass a test."""
    skipped, loops, counts = Counter(), {}, Counter()

    def keep(new):
        for loop in new:
            same = (loop.source, _content_id(loop.notes()))
            if only and not only(loop):
                skipped["loops that didn't pass the test"] += 1
            elif same in loops:
                skipped["duplicate loops"] += 1
            else:
                loops[same] = loop

    midis = sorted({f for p in paths for f in ([Path(p).expanduser()] if Path(p).expanduser().is_file() else Path(p).expanduser().rglob("*"))
                    if f.suffix.lower() in (".mid", ".midi") and not f.name.startswith(".")})
    for path in midis:
        counts["MIDI files"] += 1
        if exclude and re.search(exclude, path.name, re.IGNORECASE):
            skipped["files excluded by name"] += 1
            continue
        try:
            new = loops_from_midi(str(path))
        except Exception as error:
            skipped[f"MIDIs: {error if isinstance(error, ValueError) else 'unreadable'}"] += 1
            continue
        skipped["MIDIs with too few notes"] += not new
        keep(new)
    for path, blob in find_projects(paths):
        counts["FL projects"] += 1
        try:
            new = loops_from_project(read_project(blob, path))
        except (ValueError, IndexError) as error:
            skipped[f"projects: {error}"] += 1
            continue
        skipped["projects with nothing melodic"] += not new
        keep(new)

    loops = list(loops.values())
    print("Read " + " and ".join(f"{n} {what}" for what, n in counts.items()))
    for reason, n in skipped.most_common():
        if n:
            print(f"  skipped {n} {reason}")
    group_versions(loops)
    hold_out(loops, val_percent)
    return loops


def save_loops(loops: Sequence[Loop], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for loop in loops:
            f.write(json.dumps(asdict(loop)) + "\n")


def load_loops(path: str) -> List[Loop]:
    with gzip.open(Path(path).expanduser(), "rt") as f:
        loops = [Loop(**json.loads(line)) for line in f]
    for loop in loops:
        loop.bass, loop.chords = [tuple(n) for n in loop.bass], [tuple(n) for n in loop.chords]
        loop.lines = [[tuple(n) for n in line] for line in loop.lines]
    return loops


def to_score(parts: Sequence[Tuple[str, Sequence[Note]]], bpm: Optional[float] = None) -> symusic.Score:
    """One named track per part, so a DAW opens each on its own channel."""
    score = symusic.Score(96)
    score.tempos.append(symusic.Tempo(0, bpm or 140))
    score.time_signatures.append(symusic.TimeSignature(0, 4, 4))
    seen = Counter()
    for name, notes in parts:
        seen[name] += 1
        track = symusic.Track(name=name.capitalize() + (f" {seen[name]}" if seen[name] > 1 else ""))
        for s, l, p in notes:
            track.notes.append(symusic.Note(s * 4, l * 4, p, 100))
        score.tracks.append(track)
    return score
