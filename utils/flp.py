"""Read notes, channels and the playlist out of FL Studio projects (.flp, or a .zip holding one)."""
import re
import struct
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

Note = Tuple[float, float, int]  # start and length in beats, MIDI pitch

SAMPLER, PLUGIN = 0, 2           # channel kinds
SLIDE_FLAG, MUTED_FLAG = 8, 0x2000
PATTERN_BASE = 20480             # playlist items above this number are patterns, below it channels


@dataclass
class Channel:
    name: str = ""
    kind: int = SAMPLER
    plugin: str = ""


@dataclass
class Clip:
    """A pattern placed on the playlist. Times are in beats."""
    pattern: int
    start: float
    length: float
    offset: float                # where inside the pattern it starts playing


@dataclass
class Project:
    path: str
    tempo: float = 140.0
    channels: Dict[int, Channel] = field(default_factory=dict)
    patterns: Dict[int, Dict[int, List[Note]]] = field(default_factory=dict)  # pattern -> channel -> notes
    clips: List[Clip] = field(default_factory=list)


def _events(blob: bytes) -> Iterator[Tuple[int, object]]:
    """An .flp is a list of (id, value). The id says how the value is stored."""
    if blob[:4] != b"FLhd" or blob[14:18] != b"FLdt":
        raise ValueError("not an FL Studio project")
    pos, end = 22, 22 + struct.unpack_from("<I", blob, 18)[0]
    while pos < end:
        event = blob[pos]
        pos += 1
        if event < 192:
            size = 1 if event < 64 or event == 172 else 2 if event < 128 else 4
            value = int.from_bytes(blob[pos:pos + size], "little")
        else:  # variable length: 7 bits of the size per byte
            size = shift = 0
            while True:
                byte = blob[pos]
                pos += 1
                size |= (byte & 0x7F) << shift
                shift += 7
                if byte < 0x80:
                    break
            value = blob[pos:pos + size]
        pos += size
        if pos > end:
            raise ValueError("the project file is cut short")
        yield event, value


def _text(value: bytes) -> str:
    return value.decode("utf-16-le", "replace").split("\0")[0]


def _plugin_name(value: bytes) -> str:
    """The wrapper around a VST stores numbered records. Number 54 is the plugin's name."""
    pos = 4
    while pos + 12 <= len(value):
        record, size = struct.unpack_from("<IQ", value, pos)
        pos += 12
        if record == 54:
            return value[pos:pos + size].decode("utf-8", "replace")
        pos += size
    return ""


def _clips(value: bytes, ppq: int) -> List[Clip]:
    # Records grew over the years. Every one holds the constant 20480 at byte 4, which gives the size away.
    size = next((s for s in (88, 80, 60, 32) if len(value) % s == 0
                 and all(value[o + 4:o + 6] == b"\0\x50" for o in range(0, len(value), s))), None)
    if size is None:
        raise ValueError("unknown playlist layout")
    clips = []
    for o in range(0, len(value), size):
        start, _, item, length, _, _, _, flags = struct.unpack_from("<IHHIHHHH", value, o)
        if item > PATTERN_BASE and not flags & MUTED_FLAG:
            offset = max(0, struct.unpack_from("<i", value, o + 24)[0])
            clips.append(Clip(item - PATTERN_BASE, start / ppq, length / ppq, offset / ppq))
    return clips


def read_project(blob: bytes, path: str = "") -> Project:
    project = Project(path)
    ppq = struct.unpack_from("<H", blob, 12)[0]
    channel = pattern = arrangement = None
    playlists, current = {}, 0
    for event, value in _events(blob):
        if event == 156:
            project.tempo = value / 1000
        elif event == 65:
            pattern = project.patterns.setdefault(value, defaultdict(list))
        elif event == 224:
            for o in range(0, len(value) - 23, 24):
                start, flags, chan, length, pitch = struct.unpack_from("<IHHIH", value, o)
                if not flags & SLIDE_FLAG:
                    pattern[chan].append((start / ppq, length / ppq, pitch))
        elif event == 99:
            arrangement = value
        elif event == 100:
            current = value
        elif event == 233 and value and arrangement is not None:
            playlists[arrangement] = _clips(value, ppq)
        elif arrangement is None:  # channels come before the arrangements, mixer slots after
            if event == 64:
                channel = project.channels[value] = Channel()
            elif channel and event == 21:
                channel.kind = value
            elif channel and event == 201:
                channel.plugin = channel.plugin or _text(value)
            elif channel and event == 203:
                channel.name = _text(value)
            elif channel and event == 213:
                channel.plugin = _plugin_name(value) or channel.plugin
    project.clips = playlists.get(current) or next(iter(playlists.values()), [])
    return project


# --- which channels are melodic ---
_DRUMS = re.compile(
    r"kick|snare|clap|hat|\bhh\b|\boh\b|\bch\b|perc|crash|cymb|tom|rim|snap|shaker|ride|808|sub|vox|chant|\bfx\b|riser|"
    r"sweep|impact|hey|tag|scratch|stomp|cowbell|click|drum(?!.*steel)|spinz|zay\b|open|closed|triangle|hit\b", re.I)
_CHOPPERS = re.compile(r"slic|serato|midi out|granul", re.I)  # their "pitches" are slice numbers


def is_melodic(channel: Channel, pitches: Iterable[int]) -> bool:
    if channel.kind == PLUGIN:
        return not _CHOPPERS.search(f"{channel.plugin} {channel.name}")
    return channel.kind == SAMPLER and len(set(pitches)) >= 3 and not _DRUMS.search(channel.name)


# --- finding projects ---
def find_projects(paths: Iterable[str]) -> Iterator[Tuple[str, bytes]]:
    """Every project under these folders, looking inside zips too."""
    for root in paths:
        root = Path(root).expanduser()
        for file in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if file.name.startswith("."):
                continue
            if file.suffix.lower() == ".flp":
                yield str(file), file.read_bytes()
            elif file.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(file) as archive:
                        for name in archive.namelist():
                            if name.lower().endswith(".flp") and not Path(name).name.startswith("."):
                                yield f"{file}/{name}", archive.read(name)
                except zipfile.BadZipFile:
                    continue
