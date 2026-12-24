"""Read BPM, style and producer from filenames like "[digicore] addict 176 dsharpmin @prod_pk.mid"."""
import re
from dataclasses import dataclass, field
from typing import List, Optional

BPM_RANGE = (60, 220)

# Bracketed words that say what a file is, not what it sounds like.
NOT_STYLES = {"midi", "loop", "starter"}
STYLE_ALIASES = {"digi": "digicore", "virutal": "virtual", "fuituristic": "futuristic"}

# Add a line here for each new person whose MIDIs you train on.
PRODUCERS = {
    "h4yden": r"h4yden",
    "prod_pk": r"prod[ _]?pk|(?<![a-z0-9])pk(?![a-z0-9])",
}


@dataclass
class Metadata:
    bpm: Optional[int] = None
    styles: List[str] = field(default_factory=list)
    producers: List[str] = field(default_factory=list)


def parse_filename(filename: str) -> Metadata:
    """Pull whatever controls the filename has. Missing ones stay empty."""
    name = re.sub(r"(\.midi?)+$", "", filename.lower())

    # Take the last plausible number, so "M 10 142 prod pk" is 142.
    # A lookaround keeps "2016" and "[2010s]" from matching.
    numbers = [int(n) for n in re.findall(r"(?<!\d)\d{2,3}(?!\d)", name)]
    numbers = [n for n in numbers if BPM_RANGE[0] <= n <= BPM_RANGE[1]]

    styles = []
    for group in re.findall(r"\[(.*?)\]|\((.*?)\)", name):
        for style in "".join(group).split(","):
            style = style.strip().replace(" ", "_")
            style = STYLE_ALIASES.get(style, style)
            if style and style not in NOT_STYLES and style not in styles:
                styles.append(style)

    return Metadata(
        bpm=numbers[-1] if numbers else None,
        styles=styles,
        producers=[p for p, pattern in PRODUCERS.items() if re.search(pattern, name)],
    )


def parse_title(filename: str) -> str:
    """The song's title alone, or "" if there isn't a telling one. "[glo] Let Go 140 prod pk (autosaved)" gives "letgo"."""
    name = re.sub(r"\[.*?\]|\(.*?(\)|$)", " ", filename.lower())
    name = re.split(r"\bprod\b|@|(?<![a-z0-9])pk(?![a-z0-9])|\.mid|\.flp|\.zip", re.sub(r"^\s*h4yden\s*-", "", name))[0]
    title = re.sub(r"[^a-z]|bpm|(?<![a-z])[a-g](sharp|flat)?min(?![a-z])", "", name)
    return title if len(title) >= 5 and title != "untitled" else ""
