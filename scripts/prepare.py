"""Turn folders of MIDI files and FL Studio projects into training data, with every part labelled."""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.loops import as_pop, collect, has_varied_bass, load_loops, only_others, save_loops, to_score

# gen1.mid, gen_2.mid, ... are this model's own output. Training on it feeds its mistakes back in.
DEFAULT_EXCLUDE = r"^gen[ _-]?\d+\b"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_path", nargs="+", required=True, help="Folders or files: .mid, .flp, or .zip with an .flp inside")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "loops.jsonl.gz"))
    parser.add_argument("--export_midi", help="Also write every loop here as a MIDI with one named track per part")
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="Skip MIDIs whose name matches this regex")
    parser.add_argument("--val_percent", type=float, default=10, help="Percent of songs to hold out of training")
    parser.add_argument("--others_of", help="The folders hold other people's music, to learn from alongside the songs in this file")
    parser.add_argument("--pop", action="store_true", help="The folders hold famous songs. Keep only stretches with a bassline that moves and changes")
    args = parser.parse_args()
    if args.pop and not args.others_of:
        raise SystemExit("--pop needs --others_of data/loops.jsonl.gz, so none of it is mistaken for your music")
    if args.others_of and Path(args.out).expanduser().resolve() == Path(args.others_of).expanduser().resolve():
        raise SystemExit("--out would overwrite your own songs. Try --out data/others.jsonl.gz")

    loops = collect(args.data_path, args.exclude, 0 if args.others_of else args.val_percent, has_varied_bass if args.pop else None)
    if args.others_of:
        loops = only_others(loops, load_loops(args.others_of))
    if args.pop:
        loops = [as_pop(loop) for loop in loops]
    if not loops:
        raise SystemExit("No usable loops found.")
    save_loops(loops, args.out)
    songs = {l.song: l.held_out for l in loops}
    parts = Counter(name for l in loops for name, _ in l.named_parts())
    print(f"\n{len(loops)} loops from {len(songs)} songs ({sum(songs.values())} songs held out)")
    print("Parts: " + ", ".join(f"{n} {name}" for name, n in parts.most_common()))
    print(f"Saved to {args.out}")

    if args.export_midi:
        folder, used = Path(args.export_midi).expanduser(), Counter()
        folder.mkdir(parents=True, exist_ok=True)
        for loop in loops:
            name = re.sub(r"[^\w\s.@()\[\]-]", "", loop.name).strip() or "untitled"
            used[name.lower()] += 1  # Macs treat "Dream" and "dream" as the same file
            number = used[name.lower()]
            to_score(loop.named_parts(), loop.bpm).dump_midi(folder / f"{name}{f' {number}' if number > 1 else ''}.mid")
        print(f"Wrote {len(loops)} MIDIs to {folder}")
