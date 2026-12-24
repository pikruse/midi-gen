# midi-gen

A transformer that writes MIDI loops the way I do: a bass, chords on top, a top line, then extra lines and accents. It learns from my MIDIs and FL Studio projects.

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests
```

## 1. Prepare the data

Point it at any folders with MIDIs, `.flp` projects or zipped projects in them. It works out which notes are the bass, chords, lead, counter lines and accents.

```bash
python scripts/prepare.py --export_midi data/parts --data_path data/input \
  "$HOME/Library/CloudStorage/Dropbox/@prod_pk all beats, loops" \
  "$HOME/Library/CloudStorage/Dropbox/artist packs" \
  "$HOME/Documents/Image-Line/FL Studio/Projects"
```

This writes `data/loops.jsonl.gz`. `--export_midi` also saves every loop as a MIDI with one track per part, so you can check how it was split. Run it again whenever you have new music.

- Versions of the same song are grouped, and about 10% of songs are held out and never trained on.
- `[digicore] addict 176 @prod_pk.mid` gives a style, a BPM and a producer. A style needs at least 5 songs to count. Add new producers to `PRODUCERS` in `utils/metadata.py`.
- `gen_0.mid`, `gen_1.mid` and so on are skipped, because that's what `generate.py` calls its output.

### Learning from other people's loops too

```bash
python scripts/prepare.py --others_of data/loops.jsonl.gz --out data/others.jsonl.gz --data_path "path/to/their loops"
python scripts/train.py --run_name my-run --extra_data data/others.jsonl.gz --out_dir checkpoints/my-run
```

This leaves out drum patterns and anything that's also one of my songs. Held-out loss is still measured on my songs only, so runs with and without it can be compared.

### Learning basslines from famous songs

```bash
python scripts/get_pop.py  # a 223 MB download
python scripts/prepare.py --pop --others_of data/loops.jsonl.gz --out data/pop.jsonl.gz --data_path data/pop_midi
```

My songs repeat a lot: in 3 out of 4, the bass plays its first 4 bars twice. Famous songs show the model how a bassline can develop. `get_pop.py` collects 2,300 songs by 188 acts from the [Lakh MIDI dataset](https://colinraffel.com/projects/lmd/). `--pop` keeps the stretches where the bass moves, leans minor and changes in the second half, which leaves 1,407 loops from 470 songs. Each song gives one loop per epoch, so they don't take over.

## 2. Train

```bash
python scripts/train.py --run_name my-run --intervals --extra_data data/others.jsonl.gz data/pop.jsonl.gz \
  --epochs 20 --out_dir checkpoints/my-run
```

This is the best recipe so far. Best held-out loss on my songs, one run each:

| Run | Added | Held-out loss | Bass only |
|---|---|---|---|
| `part-aware-3` | 813 loops by other producers | 1.083 | 0.728 |
| `part-aware-5` | `--intervals` | 1.066 | 0.718 |
| `part-aware-6` | famous basslines | **1.039** | **0.682** |

Runs log to [pikruse-personal/midi-gen](https://wandb.ai/pikruse-personal/midi-gen) on W&B. Use `--no_wandb` to turn that off.

| Chart | What it tells you |
|---|---|
| `held-out/loss` | The one to watch. If it rises while `train/loss` falls, the model is memorizing |
| `held-out/rhythm`, `pitch`, `length`, `bar` | Which kind of decision it finds hard. `bar` is copy, rest or write something new |
| `feel/distance from your songs` | How far its loops are from mine on things like bass movement, syncopation and leaps. 0 is a match |
| `samples/piano rolls` | What it's writing, colored by part |

The same loops are saved as MIDIs every 5 epochs, in the run's Files tab under `samples` and in the checkpoint folder.

Checkpoints go to `--out_dir`. `model_best.pt` has the lowest held-out loss. To continue a stopped run, repeat its command with `--resume checkpoints/my-run/model_last.pt` added.

## 3. Generate

Add `--checkpoint checkpoints/my-run/model_best.pt` to use the run from above. Without it, these use `checkpoints/part-aware`, where `train.py` saves if you leave out `--out_dir`.

```bash
# eight loops, each part on its own track
python scripts/generate.py -n 8 --key D#m --bpm 176 --style digicore --producer prod_pk

# a bass that moves
python scripts/generate.py -n 8 --key Fm --busy bass=4 lead=3

# a bass that changes as it goes, instead of playing 4 bars twice
python scripts/generate.py -n 8 --key Fm --vary bass=2

# write a bass and a second line around something I already have
python scripts/generate.py -n 4 --midi my_idea.mid --parts bass counter

# keep my first 2 bars and write the rest
python scripts/generate.py -n 4 --midi my_idea.mid --prompt_bars 2
```

`--busy` goes from 1 (held notes) to 4 (constant movement), measured against my own songs. `--vary` goes from 1 to 3. About half of basslines still play their first 4 bars twice at 1, 3 in 10 at 2 and 1 in 10 at 3. Notes stay in key unless you pass `--chromatic`.

## How it works

**The language** (`utils/language.py`). A loop is written one part at a time. Each bar is a copy of an earlier bar, a rest, or something new: first its rhythm, then the pitch and length of each hit. Half the bars in my songs are exact copies, so copying is a single decision. Everything is written in C major / A minor and moved to the real key afterwards.

**The model** (`model/model.py`). A small transformer. For every token it writes, it's told which part it's on, where it is in the bar, what harmony is sounding, what the other parts are doing at that moment, and what this part did 1, 2 and 4 bars ago. Each attention head also learns how much each part should listen to each other part. With `--intervals` it also scores each note by how far it moves from the notes around it: the last one, the bass, chords and lead, and the same spot in earlier bars.
