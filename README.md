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

`--bars` sets the exact length (default 8). At the default `--temperature 1.0`, loops repeat bars about as often as the training songs do. Lower values repeat more and take fewer risks.

## Filenames are labels

`[digicore] addict 176 @prod_pk.mid` gives the model a style, a BPM and a producer.

- Styles go in `[brackets]` or `(parentheses)`, separated by commas. A style needs at least 5 songs to count.
- Add new producers to `PRODUCERS` in `utils/metadata.py`.
- Key is worked out from the notes, not the name.
- `gen1.mid`, `gen2.mid` and so on are skipped, because that's what `generate.py` calls its output. Keep that prefix on anything you export, or change the rule with `--exclude`.

## Results

Pitch loss on held-out songs (lower is better, and picking keys at random scores about 4.5). Scores cover each song's first 512 tokens, about 8 bars. The new runs used 537 training songs.

| Model | 45 held-out songs | The 15 the original model never saw |
|---|---|---|
| Original (Nov 2025) | n/a | 5.37 |
| New data loading and splits, no transposition, 20 epochs | 3.22 | 3.16 |
| + transposition, 30 epochs | 3.09 | 2.97 |
| + musical time, full-length songs, 40 epochs | **1.73** | **1.42** |
| Same, pretrained on 327 pop songs first | 1.87 | 1.57 |

## Pretraining (optional)

Pretraining on 327 POP909 songs gave a faster start but a slightly worse result, so train on your own songs first.
A much larger set might still help. That part is untested.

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
python scripts/train.py --init_from checkpoints/pretrain/model_best.pt --lr 1e-4 --out_dir checkpoints/tuned \
  --data_path data/input "$HOME/Library/CloudStorage/Dropbox/@prod_pk all beats, loops"
```

Check the license of any other set before using it. Several popular ones don't allow commercial use.
