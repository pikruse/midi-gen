"""Draw a loop as a piano roll, colored by part."""
from typing import Sequence, Tuple

from PIL import Image, ImageDraw

from utils.loops import BARS, LOOP
from utils.parts import BEAT, Note

COLORS = {"bass": "#1f3b8c", "chords": "#e08a1e", "lead": "#c2185b", "counter": "#2e9e5b", "accent": "#7b3fb5"}
Parts = Sequence[Tuple[str, Sequence[Note]]]


def draw(parts: Parts, title: str = "", width: int = 960, height: int = 300) -> Image.Image:
    pitches = [p for _, notes in parts for _, _, p in notes] or [60]
    low, high = min(pitches) - 2, max(pitches) + 3
    image = Image.new("RGB", (width, height), "white")
    pen, top = ImageDraw.Draw(image), 18
    pen.text((6, 3), title, fill="#333")
    x = 6
    for name in dict.fromkeys(name for name, _ in parts):
        pen.text((width - 300 + x, 3), name, fill=COLORS[name])
        x += 8 * len(name)

    def across(step):
        return step / LOOP * width

    row = (height - top) / (high - low)
    for beat in range(BARS * 4 + 1):
        pen.line([(across(beat * BEAT), top), (across(beat * BEAT), height)], fill="#999" if beat % 4 == 0 else "#eee")
    for name, notes in parts:
        for start, length, pitch in notes:
            y = height - (pitch - low + 1) * row
            left, right = int(across(start)), int(across(start + length)) - 2  # stops short, so repeated notes don't look like one held note
            pen.rectangle([left, y, max(left + 1, right), y + max(2, row - 1)],
                          fill=COLORS[name])
    return image
