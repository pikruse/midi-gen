import argparse
import sys
from itertools import count, islice
from pathlib import Path

import symusic
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from scripts.train import pick_device
from utils.checkpoint import load_model, read_checkpoint
from utils.dataset import load_file
from utils.tokenizer import KEYS, parse_key


def trim(score: symusic.Score, bars: int) -> symusic.Score:
    """Cut notes at the end of the last bar so the MIDI loops cleanly."""
    end = bars * 4 * score.ticks_per_quarter
    for track in score.tracks:
        for note in track.notes:
            note.duration = min(note.duration, end - note.time)
    return score


def generate_midi(args):
    device = pick_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer = load_model(read_checkpoint(args.checkpoint))
    model.to(device).eval()

    unknown = [s for s in args.style if s not in tokenizer.styles] + [
        p for p in args.producer if p not in tokenizer.producers]
    if unknown:
        raise SystemExit(f"This model doesn't know: {', '.join(unknown)}\n"
                         f"Styles: {', '.join(tokenizer.styles)}\nProducers: {', '.join(tokenizer.producers)}")

    bpm, key = args.bpm, parse_key(args.key) if args.key else None
    music = []
    if args.prompt:
        songs, problem = load_file((str(Path(args.prompt).expanduser()), "merge"))
        if problem:
            raise SystemExit(f"Can't start from {args.prompt}: {problem}")
        song = songs[0]
        starts = (song.ids == tokenizer.bar_id).nonzero()[0]
        ids = song.ids[:starts[args.prompt_bars]] if len(starts) > args.prompt_bars else song.ids
        if key is None:
            key = song.key
        shift = (key - song.key + 6) % 12 - 6  # move the prompt into the requested key by the shortest route
        music, bpm = tokenizer.transpose(ids, shift).tolist(), bpm or song.bpm

    prompt = [tokenizer.bos_id] + tokenizer.control_ids(args.producer, args.style, bpm, key) + music
    tokens = model.generate(
        torch.tensor([prompt] * args.num_samples, device=device),
        allowed_next=torch.tensor(tokenizer.allowed_next(), device=device),
        eos_id=tokenizer.eos_id, bar_id=tokenizer.bar_id, bars=args.bars or None,
        max_len=args.max_len, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
    ).tolist()

    output = Path(args.output or PROJECT_ROOT / "data" / "output" / "gen.mid").expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.output and args.num_samples == 1:
        paths = [output]
    else:  # number the files, skipping numbers already used
        numbered = (output.with_name(f"{output.stem}_{i}{output.suffix}") for i in count())
        paths = islice((p for p in numbered if not p.exists()), args.num_samples)
    for path, ids in zip(list(paths), tokens):
        score = tokenizer.decode(ids, bpm=bpm)
        if args.bars:
            score = trim(score, args.bars)
        score.dump_midi(path)
        n_bars = ids.count(tokenizer.bar_id)
        cut = "" if ids[-1] == tokenizer.eos_id else f" (hit the {len(ids)}-token limit before finishing)"
        print(f"{path}: {sum(len(t.notes) for t in score.tracks)} notes, {n_bars} bars"
              + (f", {KEYS[key]}" if key is not None else "") + cut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MIDI with a trained model",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "checkpoints" / "model_best.pt"))
    parser.add_argument("--output", help="Defaults to data/output/gen_0.mid, gen_1.mid and so on")
    parser.add_argument("--num_samples", "-n", type=int, default=1)
    parser.add_argument("--bars", type=int, default=8, help="Exact length in bars (0 = let the model decide)")
    parser.add_argument("--key", help="Like Cm, F#m or Eb")
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--style", nargs="*", default=[])
    parser.add_argument("--producer", nargs="*", default=[])
    parser.add_argument("--prompt", help="MIDI file to continue")
    parser.add_argument("--prompt_bars", type=int, default=2, help="How many bars of the prompt to keep")
    parser.add_argument("--temperature", type=float, default=1.0, help="Lower is safer, higher is more random")
    parser.add_argument("--top_k", type=int)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_len", type=int, help="Token limit (default: the model's maximum)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="auto")
    generate_midi(parser.parse_args())
