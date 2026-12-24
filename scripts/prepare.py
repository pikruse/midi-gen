"""Tokenize a large MIDI collection once, so pretraining doesn't have to reload it every run."""
import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.dataset import DEFAULT_EXCLUDE, load_songs, save_cache

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_path", nargs="+", required=True)
    parser.add_argument("--out", required=True, help="Where to write the .npz file")
    parser.add_argument("--tracks", choices=["merge", "split"], default="split")
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE)
    parser.add_argument("--only_listed", nargs="*", default=[],
                        help="Text files with one path per line. Keeps only MIDIs whose name appears in all of them")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    stems = None
    for listing in args.only_listed:
        listed = {Path(line.strip()).stem for line in Path(listing).expanduser().read_text().splitlines() if line.strip()}
        stems = listed if stems is None else stems & listed

    songs = load_songs(args.data_path, tracks=args.tracks, exclude=args.exclude, only_stems=stems, workers=args.workers)
    if not songs:
        raise SystemExit("No usable songs found.")
    out = Path(args.out).expanduser().with_suffix(".npz")
    save_cache(songs, str(out))
    print(f"Saved {len(songs)} songs, {sum(len(s.ids) for s in songs):,} tokens -> {out}")
