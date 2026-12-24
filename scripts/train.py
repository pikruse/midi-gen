import argparse
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from model.model import MidiTransformer, ModelConfig
from utils.checkpoint import load_model, load_pretrained, read_checkpoint, save_checkpoint
from utils.dataset import (DEFAULT_EXCLUDE, BucketBatchSampler, MidiDataset, collate_fn, common_values, load_songs,
                           split_songs)
from utils.tokenizer import MidiTokenizer


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def evaluate(model, loader, device, is_pitch) -> dict:
    """Loss per token on held-out songs, overall and for pitches alone."""
    model.eval()
    total = count = pitch_total = pitch_count = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        losses = F.cross_entropy(model(inputs).float().transpose(1, 2), targets, ignore_index=0, reduction="none")
        pitch = is_pitch[targets]
        total, count = total + losses.sum().item(), count + (targets != 0).sum().item()
        pitch_total, pitch_count = pitch_total + losses[pitch].sum().item(), pitch_count + pitch.sum().item()
    model.train()
    return {"val/loss": total / count, "val/pitch_loss": pitch_total / pitch_count}


def make_optimizer(model: MidiTransformer, lr: float) -> torch.optim.AdamW:
    """Weight decay on the weight matrices only, not on embeddings, norms or biases."""
    decay = [p for n, p in model.named_parameters() if p.dim() > 1 and "embedding" not in n]
    rest = [p for n, p in model.named_parameters() if p.dim() <= 1 or "embedding" in n]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


def train(args):
    device = pick_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"Using device: {device}")

    # Data
    songs = load_songs(args.data_path, tracks=args.tracks, exclude=args.exclude)
    train_songs, val_songs = split_songs(songs, args.val_percent)
    if not train_songs or not val_songs:
        raise SystemExit(f"Need songs on both sides of the split, got {len(train_songs)} train and {len(val_songs)} held out.")
    print(f"Training on {len(train_songs)} songs, holding out {len(val_songs)}")

    # Model
    resumed = read_checkpoint(args.resume) if args.resume else None
    if resumed:
        resumed["model_config"]["dropout"] = args.dropout
        model, tokenizer = load_model(resumed)
    else:
        tokenizer = MidiTokenizer(common_values(train_songs, "styles", args.min_songs_per_tag),
                                  common_values(train_songs, "producers", args.min_songs_per_tag))
        if args.init_from:
            model = load_pretrained(read_checkpoint(args.init_from), tokenizer, args.dropout, args.max_seq_len)
            print(f"Starting from pretrained {args.init_from}")
        else:
            model = MidiTransformer(ModelConfig(
                vocab_size=len(tokenizer), d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                d_ff=4 * args.d_model, max_seq_len=args.max_seq_len, dropout=args.dropout, bar_id=tokenizer.bar_id,
                first_position_id=tokenizer.first_position_id, n_positions=tokenizer.n_positions))
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} | vocab: {len(tokenizer)}")
    print(f"Styles: {', '.join(tokenizer.styles) or 'none'} | producers: {', '.join(tokenizer.producers) or 'none'}")

    seq_len = model.config.max_seq_len
    train_data = MidiDataset(train_songs, tokenizer, seq_len, transpose=args.transpose)
    val_data = MidiDataset(val_songs, tokenizer, seq_len, train=False)
    train_loader = DataLoader(train_data, batch_sampler=BucketBatchSampler(train_data.lengths, args.batch_size),
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, collate_fn=collate_fn)
    is_pitch = torch.tensor(tokenizer.is_pitch, device=device)

    # Schedule: short warmup, then cosine decay to 5% of the peak rate
    total_steps = args.max_steps or args.epochs * len(train_loader)
    eval_every = args.eval_every or len(train_loader)
    warmup = min(200, max(1, total_steps // 10))
    optimizer = make_optimizer(model, args.lr)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))

    step, evals, best_loss, stale = 0, 0, float("inf"), 0
    if resumed:
        optimizer.load_state_dict(resumed["optimizer"])
        step, evals, best_loss, stale = (resumed[k] for k in ("step", "evals", "best_loss", "stale"))
        random.seed(args.seed + step)
        torch.manual_seed(args.seed + step)
        print(f"Resuming at step {step}")

    wandb = None
    if not args.no_wandb:
        import wandb
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run_name,
                   config={**vars(args), **model.config.to_dict(), "n_params": n_params,
                           "n_train_songs": len(train_songs), "n_val_songs": len(val_songs)})

    autocast = nullcontext()
    if device.type == "cuda" or (device.type == "cpu" and args.cpu_bf16):
        autocast = torch.autocast(device.type, dtype=torch.bfloat16)

    out_dir = Path(args.out_dir)
    print(f"\nTraining for {total_steps} steps, checking held-out songs every {eval_every}\n")
    running, seen, started, done = 0.0, 0, time.time(), step >= total_steps
    while not done:
        for inputs, targets in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            inputs, targets = inputs.to(device), targets.to(device)
            with autocast:
                logits = model(inputs)
            loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            step += 1
            running, seen = running + loss.item(), seen + 1
            done = step >= total_steps

            if step % eval_every and not done:
                continue

            evals += 1
            metrics = {"train/loss": running / seen, **evaluate(model, val_loader, device, is_pitch),
                       "train/learning_rate": lr_at(step - 1), "epoch": step / len(train_loader)}
            running, seen = 0.0, 0
            improved = metrics["val/loss"] < best_loss
            best_loss, stale = (metrics["val/loss"], 0) if improved else (best_loss, stale + 1)
            print(f"epoch {metrics['epoch']:6.1f} | step {step:6d} | train {metrics['train/loss']:.3f} | "
                  f"held-out {metrics['val/loss']:.3f} (pitch {metrics['val/pitch_loss']:.3f}) | "
                  f"{(time.time() - started) / 60:.1f} min{'  <- best' if improved else ''}", flush=True)
            if wandb:
                wandb.log({**metrics, "val/best_loss": best_loss}, step=step)

            state = dict(optimizer=optimizer.state_dict(), step=step, evals=evals, best_loss=best_loss, stale=stale,
                         metrics=metrics, args=vars(args))
            save_checkpoint(out_dir / "model_last.pt", model, tokenizer, **state)
            if improved:
                save_checkpoint(out_dir / "model_best.pt", model, tokenizer, metrics=metrics)
            if args.snapshot_every and evals % args.snapshot_every == 0:
                save_checkpoint(out_dir / f"model_step{step}.pt", model, tokenizer, metrics=metrics)
            if args.patience and stale >= args.patience:
                print(f"\nStopping: no better on held-out songs for {args.patience} checks")
                done = True
            if done:
                break

    print(f"\nDone. Best held-out loss {best_loss:.3f}. Checkpoints are in {out_dir}")
    if wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MIDI transformer",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--data_path", nargs="+", default=[str(PROJECT_ROOT / "data" / "input")],
                      help="Folders (searched recursively), MIDI files, or .npz files from prepare.py")
    data.add_argument("--tracks", choices=["merge", "split"], default="merge",
                      help="merge: a file's melodic tracks become one song. split: each track is its own song")
    data.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="Skip filenames matching this regex")
    data.add_argument("--val_percent", type=float, default=10, help="Percent of songs to hold out")
    data.add_argument("--transpose", type=int, default=6, help="Shift each song by up to this many semitones (0 = off)")
    data.add_argument("--min_songs_per_tag", type=int, default=5, help="Ignore styles and producers rarer than this")

    model = parser.add_argument_group("model")
    model.add_argument("--d_model", type=int, default=256)
    model.add_argument("--n_heads", type=int, default=4)
    model.add_argument("--n_layers", type=int, default=4)
    model.add_argument("--max_seq_len", type=int, default=1024)
    model.add_argument("--dropout", type=float, default=0.1)

    run = parser.add_argument_group("training")
    run.add_argument("--init_from", help="Fine-tune this pretrained checkpoint (keeps its --d_model, --n_heads and --n_layers)")
    run.add_argument("--resume", help="Continue a run from its model_last.pt")
    run.add_argument("--epochs", type=int, default=100)
    run.add_argument("--max_steps", type=int, help="Train for this many steps instead of --epochs")
    run.add_argument("--batch_size", type=int, default=8)
    run.add_argument("--lr", type=float, default=1e-3)
    run.add_argument("--eval_every", type=int, help="Steps between held-out checks (default: once per epoch)")
    run.add_argument("--patience", type=int, default=15, help="Stop after this many checks without improvement (0 = never)")
    run.add_argument("--snapshot_every", type=int, default=10, help="Keep an extra checkpoint every N checks (0 = off)")
    run.add_argument("--out_dir", default=str(PROJECT_ROOT / "checkpoints"))
    run.add_argument("--device", default="auto")
    run.add_argument("--cpu_bf16", action="store_true", help="Use bfloat16 on CPUs that support it")
    run.add_argument("--seed", type=int, default=0)

    log = parser.add_argument_group("logging")
    log.add_argument("--no_wandb", action="store_true")
    log.add_argument("--wandb_project", default="midi-gen")
    log.add_argument("--wandb_entity", default="pikruse-personal")
    log.add_argument("--wandb_run_name")
    train(parser.parse_args())
