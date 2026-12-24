# Handoff notes

Context for whoever picks this up next, as of 24 Dec 2026. The README covers how to use everything.

## What Peter asked for

1. W&B runs in the `midi-gen` project, visible while they train.
2. More training data from Peter's FL Studio projects, with bass, melodies, accents and so on as separate parts.
3. A model that knows the usual structure: bass, chords on top, a top line, lead variations, accents.
4. Fixes for three things Peter heard: bass with no bounce, melodies with no rhythm, melodies out of key.
5. More varied basslines, learned from famous pop songs.

## Where it stands

**The best model is `part-aware-6`**, saved as `checkpoints/part-aware-6/model_best.pt` on Peter's Mac. Checkpoints and data aren't in git. `generate.py` uses the first run, `checkpoints/part-aware`, unless you pass `--checkpoint`.

**It measures close to Peter's songs, but Peter hasn't said yet how it sounds.** The first 12 loops from it are in `data/output/part-aware-6`.

Held-out loss is on the same 83 songs of Peter's every time, so these can be compared. Each is a single run.

| Run | W&B | What was new | Held-out loss |
|---|---|---|---|
| `part-aware-1` | `nllgq3k3` | First full run, stopped after 29 epochs | 1.133 |
| `part-aware-2` | `vr5zaiza` | Same data, 20 epochs | 1.115 |
| `part-aware-3` | `bf9udxq6` | 813 loops by other producers | 1.083 |
| `part-aware-4` | `rxbhjsja` | `part-aware-3` fine-tuned on Peter's songs only. Didn't help | 1.088 |
| `part-aware-5` | `u6inn8m3` | `part-aware-3` with `--intervals` | 1.066 |
| `part-aware-6` | `s6m13xv5` | `part-aware-5` with 1,407 loops from famous songs | **1.039** |
| `part-aware-7` | `5jl3q52a` | `part-aware-6`, skipping the second half of loops that repeat. Didn't help, so the code is gone | 1.044 |

## How close it is to Peter's songs

`better-training` is the model from before the parts. These are 618 loops from Peter's MIDIs, 96 from `better-training` and 100 from `part-aware-6`.

| | Peter's songs | `better-training` | `part-aware-6` |
|---|---|---|---|
| Bass jumps bigger than a fifth | 5% | 20% | 6% |
| Bass hits per bar | 3.2 | 2.8 | 3.0 |
| Lead hits on 1/16 syncopation | 16% | 11% | 14% |
| Second line hits on 1/16 syncopation | 16% | 9% | 15% |
| Lead repeating the same note | 14% | 26% | 24% |
| Notes in key, worst loop | 88% | 68% | 100% |
| Bass playing its first 4 bars twice | 78% | not measured | 66%, or 25% with `--vary bass=2` |

Except for the last row, every loop was merged and split again with `split_voices`, because `better-training` didn't write separate parts. Measure a new model the same way before comparing. The splitting also makes leads look more repetitive than they are: in the lead `part-aware-6` wrote, 18% of notes repeat the one before.

## Things worth knowing

- **W&B:** use the `pikruse-personal` entity. `pikruse` was refused with "permission denied".
- **Half of Peter's bars are exact copies** of the bar 1, 2 or 4 back, and 60 one-beat rhythms cover 99.7% of the writing. The token language is built on that. It's also why basslines repeat, and `--vary` is the way around it.
- **`top_p` leaves rhythms alone.** Offbeat rhythms are each rare, so cutting unlikely ones left only 4% of lead notes syncopated. With no cutoff at all, a bassline sometimes leaps across the keyboard. This changed after `part-aware-7`, so the `feel` charts up to that run can't be compared with later ones. Loss charts can.
- **Famous songs need filtering.** Many lean major or hammer one note, so `has_varied_bass` in `utils/loops.py` keeps only about 4% of their 8-bar stretches.
- **The famous songs and other producers' loops are other people's music.** None of 150 basslines from `part-aware-6` shared more than 7 notes in a row with a famous song. Check again after retraining.
- **Pop-K and GigaMIDI are for non-commercial use only**, so they weren't used.
- **Memory:** Peter's Mac has 16 GB. Training takes about 5.5 GB, so do one run at a time. Write loops on the CPU, which is the default: 100 loops on the Mac GPU could take 20 GB.
- **Velocity is dropped.** About 80% of Peter's notes are at 100, so every note comes out at 100.
- **Pretraining on 327 pop songs didn't help** the model before this one.
- **Peter's 808 patterns are less busy than the synth basses** (2.5 hits per bar against 3.2), so they're left out.
- **The FL Studio reader was checked** note for note against Runout's on 8 projects.
- **The splitter was checked** on 155 voices that also had their own FL channel: 94-97% of a voice's notes stay together. Its weak spots are two lines that strictly take turns, which are read as one, and low held lines in FL projects, which sometimes get called a counter instead of the bass. `data/parts` has every loop as a MIDI with one track per part, for checking by ear.

## Next steps

1. Get Peter's verdict on the loops in `data/output/part-aware-6`.
2. Train `part-aware-6` again with another `--seed`, about 22 minutes on Peter's Mac. That shows how much of the gap between runs is luck.
3. Look for more loops by producers close to Peter's style. Per loop, they helped more than famous songs did.
4. Check whether part attention earns its place (`part_attention=False` in `ModelConfig`). The model as a whole beat a plain transformer on the same data (3.47 against 3.63 held-out loss per note), but this comparison never finished.
5. Then tune dropout and size. `d_model=256`, 4 layers and dropout 0.2 were starting guesses.
