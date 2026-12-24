import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import re
import sys
from itertools import count, islice
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from scripts.train import pick_device
from utils.checkpoint import load_model, read_checkpoint
from utils.compose import Plan, write_loops
from utils.language import BUSY_LEVELS, MOST_COPIES
from utils.loops import BARS, PART_NAMES, loops_from_midi, to_score
from utils.parts import BAR, KEYS


def parse_key(text: str) -> int:
    """Turn "D#m", "dsharpmin", "Eb" or "F major" into an index into KEYS."""
    match = re.fullmatch(r"([a-g])(sharp|#|flat|b)?\s*(minor|min|m|major|maj)?", text.strip().lower())
    if not match:
        raise SystemExit(f"Can't read key {text!r}. Try something like Cm, F#m or Eb.")
    note, accidental, quality = match.groups()
    pitch = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[note]
    pitch += {"sharp": 1, "#": 1, "flat": -1, "b": -1, None: 0}[accidental]
    return (pitch + (3 if quality in ("minor", "min", "m") else 0)) % 12


def parse_levels(items, option: str = "--busy", highest: int = BUSY_LEVELS) -> dict:
    """Turn ["bass=4", "lead=3"] into {"bass": 4, "lead": 3}."""
    levels = {}
    for item in items:
        part, _, level = item.partition("=")
        if part not in PART_NAMES or not level.isdigit() or not 1 <= int(level) <= highest:
            raise SystemExit(f"Can't read {option} {item}. Use a part and a level from 1 to {highest}, like bass={highest}.")
        levels[part] = int(level)
    return levels


def generate(args):
    device = pick_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, language = load_model(read_checkpoint(args.checkpoint))
    model.to(device)

    unknown = [s for s in args.style if s not in language.styles] + [p for p in args.producer if p not in language.producers]
    if unknown:
        raise SystemExit(f"This model doesn't know: {', '.join(unknown)}\n"
                         f"Styles: {', '.join(language.styles)}\nProducers: {', '.join(language.producers)}")

    bpm, key = args.bpm, parse_key(args.key) if args.key else None
    keep, openings, parts = [], {}, args.parts
    if args.midi:
        try:
            loop = loops_from_midi(str(Path(args.midi).expanduser()))[0]
        except (ValueError, IndexError, RuntimeError) as error:
            raise SystemExit(f"Can't use {args.midi}: {error or 'too few notes'}")
        key = loop.key if key is None else key
        bpm = bpm or loop.bpm
        theirs = [(name, language.encode_part(name, notes, loop.key)) for name, notes in loop.named_parts()]
        if args.prompt_bars:
            openings = {}
            for name, tokens in theirs:
                openings.setdefault(name, tokens)
            parts = parts or list(openings)
        else:
            parts = parts or [p for p in ("bass", "chords", "lead", "counter") if p not in dict(theirs)] or ["counter"]
            keep = [(name, tokens) for name, tokens in theirs if name not in parts or name in MOST_COPIES]
        print(f"Read {args.midi}: {', '.join(name for name, _ in theirs)} in {KEYS[loop.key]}")
    parts = parts or ["bass", "chords", "lead", "counter"]

    plan = Plan(parts, language.control_tokens(args.producer, args.style, bpm, key), keep, parse_levels(args.busy),
                parse_levels(args.vary, "--vary", 3), openings, args.prompt_bars)
    if key is None:
        key = int(torch.randint(12, (1,)))
    scribes = write_loops(model, language, [plan] * args.num_samples, args.temperature, args.top_p, not args.chromatic)

    output = Path(args.output or PROJECT_ROOT / "data" / "output" / "gen.mid").expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.output and args.num_samples == 1:
        paths = [output]
    else:  # number the files, skipping numbers already used
        numbered = (output.with_name(f"{output.stem}_{i}{output.suffix}") for i in count())
        paths = islice((p for p in numbered if not p.exists()), args.num_samples)
    for path, scribe in zip(list(paths), scribes):
        written = [(name, [(s, min(l, args.bars * BAR - s), p) for s, l, p in notes if s < args.bars * BAR])
                   for name, notes in scribe.notes(key)]
        written = [(name, notes) for name, notes in written if notes]
        if args.one_track:
            written = [("loop", sorted(n for _, notes in written for n in notes))]
        to_score(written, bpm).dump_midi(path)
        print(f"{path}: {KEYS[key]}, " + ", ".join(f"{name} {len(notes)}" for name, notes in written))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write MIDI loops with a trained model",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints" / "part-aware" / "model_best.pt"))
    parser.add_argument("--num_samples", "-n", type=int, default=1)
    parser.add_argument("--output", help="Defaults to data/output/gen_0.mid, gen_1.mid and so on")
    parser.add_argument("--one_track", action="store_true", help="Put every part on one track, like a MIDI export")

    music = parser.add_argument_group("what to write")
    music.add_argument("--parts", nargs="+", choices=PART_NAMES, help="Parts to write, in this order "
                                                                       "(default: bass chords lead counter)")
    music.add_argument("--busy", nargs="*", default=[], metavar="PART=LEVEL",
                       help="How busy a part is, from 1 (held notes) to 4 (constant movement), like bass=4 lead=3")
    music.add_argument("--vary", nargs="*", default=[], metavar="PART=LEVEL",
                       help="Repeat a part less, like bass=2. About half of basslines still play their first 4 bars twice at 1, "
                            "3 in 10 at 2 and 1 in 10 at 3")
    music.add_argument("--key", help="Like Cm, F#m or Eb")
    music.add_argument("--bpm", type=float)
    music.add_argument("--style", nargs="*", default=[])
    music.add_argument("--producer", nargs="*", default=[])
    music.add_argument("--bars", type=int, default=BARS, choices=[4, BARS])

    start = parser.add_argument_group("starting from your own MIDI")
    start.add_argument("--midi", help="Keep this MIDI and write --parts around it")
    start.add_argument("--prompt_bars", type=int, default=0, help="Instead, keep only this many bars and write the rest")

    choice = parser.add_argument_group("how adventurous")
    choice.add_argument("--temperature", type=float, default=1.1, help="Lower is safer, higher is stranger")
    choice.add_argument("--top_p", type=float, default=0.95, help="Lower rules out more of the unlikely notes. Rhythms aren't affected")
    choice.add_argument("--chromatic", action="store_true", help="Allow notes outside the key")
    choice.add_argument("--seed", type=int)
    choice.add_argument("--device", default="cpu", help="A Mac GPU (mps) is slower at this and uses far more memory")
    generate(parser.parse_args())
