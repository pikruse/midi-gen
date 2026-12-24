import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # anything the Mac GPU can't do runs on the CPU instead
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")  # hand unused GPU memory back early, so training stays around 5 GB

import argparse
import copy
import math
import random
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from model.model import ModelConfig
from utils.checkpoint import build_model, load_model, read_checkpoint, save_checkpoint
from utils.compose import Plan, write_loops
from utils.dataset import LoopDataset, SongSampler, collate
from utils.feel import distance, measure, summarize, variety
from utils.language import KINDS, PITCH, PITCHES, STACK, Language
from utils.loops import load_loops, to_score
from utils.parts import KEYS

SAMPLE_PARTS = ["bass", "chords", "lead", "counter"]


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def evaluate(model, loader, device, language) -> dict:
    """Loss on held-out songs, overall and for each kind of decision."""
    model.eval()
    out_of_key = torch.tensor(~language.pitches_in_key, device=device)
    out_of_key[:language.pitch0] = out_of_key[language.control0:] = False
    total, count = np.zeros(len(KINDS)), np.zeros(len(KINDS))
    wrong = asked = 0.0
    for tokens, slots, targets in loader:
        tokens, slots, targets = tokens.to(device), slots.to(device), targets.to(device)
        logits = model(tokens, slots)[0].float()
        losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=0, reduction="none")
        for kind in range(len(KINDS)):
            here = (slots[..., 0] == kind) & (targets != 0)
            total[kind] += losses[here].sum().item()
            count[kind] += here.sum().item()
        choosing = (slots[..., 0] == PITCH) & (targets != 0)
        wrong += (logits.softmax(-1) * out_of_key).sum(-1)[choosing].sum().item()
        asked += choosing.sum().item()
    model.train()
    results = {"held-out/loss": total.sum() / count.sum(), "held-out/out-of-key chance": wrong / max(1, asked)}
    return results | {f"held-out/{name}": total[k] / count[k] for k, name in enumerate(KINDS) if count[k]}


def make_optimizer(model, lr: float) -> torch.optim.AdamW:
    """Weight decay on the weight matrices only, not on embeddings, norms, biases or attention biases."""
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    decay = [p for p in model.parameters() if p.dim() == 2 and id(p) not in embeddings]
    chosen = {id(p) for p in decay}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


def fullest_per_song(loops):
    """One loop per held-out song, so a song with many versions counts once."""
    songs = defaultdict(list)
    for loop in loops:
        songs[loop.song].append(loop)
    return [max(versions, key=lambda l: len(l.notes())) for versions in songs.values()]


def log_samples(wandb, model, language, real, varied, folder: Path, n: int = 24, show: int = 4) -> dict:
    """Write loops, measure how they feel next to the real songs, and keep a few as MIDIs and drawings."""
    from utils.preview import draw
    rng = random.Random(0)  # the same keys and tempos every time, so checks can be compared
    asks = [(rng.randrange(12), rng.choice([130, 140, 150, 160, 170])) for _ in range(n)]
    plans = [Plan(parts=SAMPLE_PARTS, controls=language.control_tokens(["prod_pk"], [], bpm, key)) for key, bpm in asks]
    writer = copy.deepcopy(model).to("cpu")  # writes several times faster than a Mac GPU, in a fraction of the memory
    loops = [s.notes(key) for s, (key, _) in zip(write_loops(writer, language, plans), asks)]
    made = summarize([measure(parts, key) for parts, (key, _) in zip(loops, asks)])
    results = {"feel/distance from your songs": distance(made, real)}
    made |= summarize([variety(parts) for parts in loops])
    results |= {f"feel/{name}": mean for name, (mean, _) in made.items()}
    folder.mkdir(parents=True, exist_ok=True)
    for i, (parts, (key, bpm)) in enumerate(list(zip(loops, asks))[:show]):
        path = folder / f"gen_{i + 1} {KEYS[key].split('/')[1]} {bpm}.mid"  # prepare.py skips names like this
        to_score(parts, bpm).dump_midi(path)
        if wandb:
            wandb.save(str(path), base_path=str(folder.parent.parent), policy="now")
    if wandb:
        rows = [[name, round(mean, 3), round(made[name][0], 3)] for name, (mean, _) in (real | varied).items() if name in made]
        results["feel/table"] = wandb.Table(columns=["measure", "your songs", "model"], data=rows)
        results["samples/piano rolls"] = [wandb.Image(draw(parts, f"loop {i + 1}, {bpm} BPM"))
                                          for i, (parts, (_, bpm)) in enumerate(zip(loops, asks))][:show]
    return results


def train(args):
    device = pick_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Using device: {device}")

    if not Path(args.data).expanduser().exists():
        raise SystemExit(f"{args.data} doesn't exist yet. Make it with scripts/prepare.py (see the README).")
    loops = load_loops(args.data)
    train_loops, held_out = [l for l in loops if not l.held_out], fullest_per_song([l for l in loops if l.held_out])
    if not train_loops or not held_out:
        raise SystemExit("There need to be songs on both sides of the split. Add more songs, or raise --val_percent in prepare.py.")
    n_songs = len({l.song for l in train_loops})
    print(f"Training on {len(train_loops)} loops from {n_songs} songs, holding out {len(held_out)} songs")

    # Model
    resumed = read_checkpoint(args.resume) if args.resume else None
    starting = resumed or (read_checkpoint(args.init_from) if args.init_from else None)
    if starting:
        starting["model_config"]["dropout"] = args.dropout
        model, language = load_model(starting)
    else:
        language = Language.from_loops(train_loops, args.min_songs_per_tag)
        intervals = dict(intervals=True, first_pitch=language.pitch0, n_pitches=len(PITCHES)) if args.intervals else {}
        model = build_model(ModelConfig(vocab_size=len(language), d_model=args.d_model, n_heads=args.n_heads,
                                        n_layers=args.n_layers, dropout=args.dropout, **intervals), language)
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} | vocabulary: {len(language)}")
    print(f"Styles: {', '.join(language.styles) or 'none'} | producers: {', '.join(language.producers) or 'none'}")

    others = []
    for path in args.extra_data or []:
        first_free = 1 + max(l.song for l in loops + others)
        others += [replace(l, song=l.song + first_free) for l in load_loops(path)]
    pop = [l for l in others if l.source == "pop"]
    if others:
        print(f"Also learning from {len(others)} loops by other people, from {len({l.song for l in others})} songs"
              + (f". {len(pop)} are from {len({l.song for l in pop})} famous songs, which give one each per epoch" if pop else ""))
    train_data = LoopDataset(train_loops + others, language)
    train_loader = DataLoader(train_data, batch_sampler=SongSampler(train_data, args.batch_size), collate_fn=collate)
    val_data = LoopDataset(sorted(held_out, key=lambda l: len(l.notes())), language, train=False)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, collate_fn=collate)
    real, varied = summarize([measure(l.named_parts(), l.key) for l in loops]), summarize([variety(l.named_parts()) for l in loops])

    # Schedule: short warmup, then cosine decay to 5% of the peak rate
    total_steps = args.epochs * len(train_loader)
    warmup = min(100, max(1, total_steps // 10))
    optimizer = make_optimizer(model, args.lr)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total_steps - warmup)))))

    step, first_epoch, best, stale = 0, 1, float("inf"), 0
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        step, first_epoch, best, stale = resumed["step"], resumed["epoch"] + 1, resumed["best"], resumed["stale"]
        random.seed(args.seed + step)
        torch.manual_seed(args.seed + step)
        print(f"Resuming after epoch {resumed['epoch']}")

    wandb = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.run_name,
                         id=resumed.get("wandb_id") if resumed else None, resume="allow" if resumed else None,
                         config={**vars(args), **model.config.to_dict(), "n_params": n_params, "train_loops": len(train_loops),
                                 "train_songs": n_songs, "held_out_songs": len(held_out), "extra_loops": len(others), "pop_loops": len(pop)})
        wandb.define_metric("epoch")
        for group in ("held-out/*", "feel/*", "samples/*"):
            wandb.define_metric(group, step_metric="epoch")
        print(f"Watch it at {run.url}" if run.url else "Logging offline. Upload later with: wandb sync <run folder>")

    autocast = nullcontext()
    if device.type == "cuda" or (device.type == "cpu" and args.cpu_bf16):
        autocast = torch.autocast(device.type, dtype=torch.bfloat16)

    out_dir = Path(args.out_dir)
    started = time.time()
    print(f"\n{args.epochs} epochs of {len(train_loader)} steps\n")
    for epoch in range(first_epoch, args.epochs + 1):
        running, seen = 0.0, 0
        for tokens, slots, targets in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            tokens, slots, targets = tokens.to(device), slots.to(device), targets.to(device)
            with autocast:
                logits = model(tokens, slots)[0]
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            step += 1
            running, seen = running + loss.item(), seen + 1
            if wandb and step % 10 == 0:
                wandb.log({"train/loss": loss.item(), "train/learning rate": lr_at(step - 1), "epoch": step / len(train_loader)})

        results = evaluate(model, val_loader, device, language)
        improved = results["held-out/loss"] < best
        best, stale = (results["held-out/loss"], 0) if improved else (best, stale + 1)
        last = epoch == args.epochs or (args.patience and stale >= args.patience)
        line = (f"epoch {epoch:3d} | train {running / seen:.3f} | held-out {results['held-out/loss']:.3f} "
                f"(rhythm {results['held-out/rhythm']:.3f}, pitch {results['held-out/pitch']:.3f}) | "
                f"{(time.time() - started) / 60:.1f} min{'  <- best' if improved else ''}")

        state = dict(optimizer=optimizer.state_dict(), step=step, epoch=epoch, best=float(best), stale=stale, args=vars(args),
                     results={k: float(v) for k, v in results.items()}, wandb_id=run.id if wandb else None)
        save_checkpoint(out_dir / "model_last.pt", model, language, **state)
        if improved:
            save_checkpoint(out_dir / "model_best.pt", model, language, epoch=epoch, results=state["results"])
        if args.snapshot_every and epoch % args.snapshot_every == 0:
            save_checkpoint(out_dir / f"model_epoch{epoch}.pt", model, language, epoch=epoch, results=state["results"])

        if args.sample_every and (epoch % args.sample_every == 0 or last):
            results |= log_samples(wandb, model, language, real, varied, out_dir / "samples" / f"epoch {epoch}")
            line += f" | {results['feel/distance from your songs']:.2f} from your songs"
        print(line, flush=True)
        if wandb:
            wandb.log({**results, "train/epoch loss": running / seen, "held-out/best": best, "epoch": epoch})
        if last:
            break

    if stale and args.patience and stale >= args.patience:
        print(f"\nStopped early: no better on held-out songs for {args.patience} epochs")
    print(f"\nDone. Best held-out loss {best:.3f}. Checkpoints are in {out_dir}")
    if wandb:
        artifact = wandb.Artifact("loop-model", type="model", metadata={"held-out loss": best})
        artifact.add_file(str(out_dir / "model_best.pt"))
        wandb.log_artifact(artifact)
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the loop model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "loops.jsonl.gz"), help="Made by prepare.py")
    parser.add_argument("--extra_data", nargs="+", help="More loops to learn from, by anyone. The vocabulary and the held-out songs still come from --data")
    parser.add_argument("--min_songs_per_tag", type=int, default=5, help="Ignore styles and producers rarer than this")

    model = parser.add_argument_group("model")
    model.add_argument("--d_model", type=int, default=256)
    model.add_argument("--n_heads", type=int, default=4)
    model.add_argument("--n_layers", type=int, default=4)
    model.add_argument("--dropout", type=float, default=0.2)
    model.add_argument("--intervals", action="store_true", help="Also score notes by how far they move from the notes around them")

    run = parser.add_argument_group("training")
    run.add_argument("--init_from", help="Start from another checkpoint's weights, with its size and vocabulary")
    run.add_argument("--resume", help="Continue a run from its model_last.pt")
    run.add_argument("--epochs", type=int, default=60)
    run.add_argument("--batch_size", type=int, default=16)
    run.add_argument("--lr", type=float, default=1e-3)
    run.add_argument("--patience", type=int, default=15, help="Stop after this many epochs without improvement (0 = never)")
    run.add_argument("--snapshot_every", type=int, default=10, help="Keep an extra checkpoint every N epochs (0 = off)")
    run.add_argument("--sample_every", type=int, default=5, help="Write and measure loops every N epochs (0 = off)")
    run.add_argument("--out_dir", default=str(PROJECT_ROOT / "checkpoints" / "part-aware"))
    run.add_argument("--device", default="auto")
    run.add_argument("--cpu_bf16", action="store_true", help="Use bfloat16 on CPUs that support it")
    run.add_argument("--seed", type=int, default=0)

    log = parser.add_argument_group("logging")
    log.add_argument("--no_wandb", action="store_true")
    log.add_argument("--wandb_project", default="midi-gen")
    log.add_argument("--wandb_entity", default="pikruse-personal")
    log.add_argument("--run_name")
    train(parser.parse_args())
