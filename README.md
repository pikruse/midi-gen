# midi-gen

A small GPT-style transformer that writes MIDI loops. You can ask for a key, BPM, style or producer, or have it continue a loop you started.

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests
```

Keep the pinned `miditok`, `symusic` and `tokenizers` versions. They define the model's vocabulary, so a checkpoint made with one version may not load with another.

## Train

Pass any number of folders. Subfolders are searched and duplicates are removed, so overlapping folders are fine.

```bash
python scripts/train.py --data_path data/input \
  "$HOME/Library/CloudStorage/Dropbox/@prod_pk all beats, loops" \
  "$HOME/Library/CloudStorage/Dropbox/artist packs"
```

About 10% of songs are held out and never trained on. Each check prints the loss on them, and that number is the one to watch: if it rises while `train` falls, the model is memorizing.

| File in `checkpoints/` | What it is |
|---|---|
| `model_best.pt` | Lowest held-out loss. Start here |
| `model_step*.pt` | Saved every 10 checks. Worth a listen, since later ones can sound better than their loss suggests |
| `model_last.pt` | Continue with `--resume checkpoints/model_last.pt` and the same options |

## Generate

```bash
python scripts/generate.py -n 8 --key D#m --bpm 176 --style digicore --producer prod_pk
python scripts/generate.py -n 8 --prompt my_loop.mid --prompt_bars 2   # keep 2 bars, write the rest
```

`--bars` sets the exact length (default 8). `--temperature` defaults to 0.8. Raise it for stranger ideas, which also repeat less from bar to bar.

## Filenames are labels

`[digicore] addict 176 @prod_pk.mid` gives the model a style, a BPM and a producer.

- Styles go in `[brackets]` or `(parentheses)`, separated by commas. A style needs at least 5 songs to count.
- Add new producers to `PRODUCERS` in `utils/metadata.py`.
- Key is worked out from the notes, not the name.
- `gen1.mid`, `gen2.mid` and so on are skipped, because they look like this model's own output. Change that with `--exclude`.

## Pretrain, then fine-tune

A few hundred songs isn't much, so it helps to learn general music from a large set first.
[PDMX](https://zenodo.org/records/15571083) has over 220,000 public-domain scores and its authors describe it as usable commercially.
Download `mid.tar.gz` (214 MB) and `subset_paths.tar.gz` (29 MB) and unpack both into `data/pdmx`.

```bash
# 1. Tokenize it once
python scripts/prepare.py --data_path data/pdmx --out data/pdmx.npz \
  --only_listed data/pdmx/subset_paths/no_license_conflict.txt data/pdmx/subset_paths/deduplicated.txt

# 2. Pretrain a bigger model (use a GPU)
python scripts/train.py --data_path data/pdmx.npz --out_dir checkpoints/pretrain \
  --d_model 512 --n_heads 8 --n_layers 8 --batch_size 32 --lr 3e-4 --max_steps 100000 --eval_every 2000

# 3. Fine-tune on your own songs
python scripts/train.py --init_from checkpoints/pretrain/model_best.pt --lr 1e-4 \
  --data_path data/input "$HOME/Library/CloudStorage/Dropbox/@prod_pk all beats, loops"
```

Check the license of any other set before using it. Several popular ones don't allow commercial use.
