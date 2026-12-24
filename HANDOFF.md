# Handoff notes

Context for whoever picks this up next. The README covers how to use everything.

## What Peter asked for

1. W&B runs in his `midi-gen` project, visible while they train.
2. More training data from his FL Studio projects, with bass, melodies, accents and so on as separate parts.
3. A model that knows his usual structure: bass, chords on top, a top line, lead variations, accents.
4. Fixes for three things he heard: bass with no bounce, melodies with no rhythm, melodies out of key.

## Where it stands

**Not yet known: whether the new model sounds better.** It has only had 10-epoch comparison runs on a small CPU. The first full run is `part-aware-1` (`nllgq3k3`), started on his laptop on 23 Dec 2026.

| | Done | Checked how |
|---|---|---|
| W&B logging | Yes | Offline runs, then his live run. My earlier runs are in his `wandb/` folder, ready for `wandb sync` |
| FL Studio data | Yes: 1,565 loops from 862 songs | Note for note against Runout's reader on 8 projects |
| Splitting one-track MIDIs into parts | Yes | 155 voices that also had their own FL channel: 94-97% of a voice's notes stay together |
| Part-aware model | Yes | Held-out loss per note 3.47, against 3.63 for a plain transformer on the same data |
| Staying in key | Guaranteed when generating | Tests, even with random weights. `--chromatic` turns it off |
| Bass bounce and melody rhythm | **Unproven** | Needs the full run, then `utils/feel.py` |
| Mac GPU | Yes, about 30 seconds an epoch | His run is using it |

## What the last model got wrong

Measured on 96 loops from the `better-training` model and 465 of his own. These are the numbers to beat.

| | His songs | Last model |
|---|---|---|
| Bass jumps bigger than a fifth | 5% | 20% |
| Bass hits per bar | 3.2 | 2.8 |
| Lead hits on 1/16 syncopation | 17% | 11% |
| Second line hits on 1/16 syncopation | 18% | 9% |
| Lead repeating the same note | 14% | 26% |
| Notes in key, worst loops | rarely under 90% | 68%, 88%, 88%, 90% |

Averages hide the problem: that model was 98% in key overall. Look at the worst loops too. These came from splitting each loop with `split_voices`, so measure a new model the same way before comparing.

## Things worth knowing

- **W&B:** use the `pikruse-personal` entity. `pikruse` was refused with "permission denied" (his first two runs in Nov 2025).
- **Half his bars are exact copies** of the bar 1, 2 or 4 back, and 60 one-beat rhythms cover 99.7% of his writing. The token language is built on that.
- **Velocity is dropped.** About 80% of his notes are at 100, so every note comes out at 100.
- **Pretraining on 327 pop songs didn't help** the previous model.
- **His 808 patterns are less busy than his synth basses** (2.5 hits per bar against 3.2), so they're left out.
- **Weak spots in the splitter:** two lines that strictly take turns are read as one, and low held lines in FL projects sometimes get called a counter instead of the bass. `data/parts` has every loop as a MIDI with one track per part, for checking by ear.

## Next steps

1. When `part-aware-1` finishes, generate about 100 loops and compare them with the table above.
2. Try the `interval-scoring` branch. It scores notes by their interval from the last note, the bass and earlier bars, as well as by pitch. Tests pass, but it has never been trained. Set `intervals=True`, `first_pitch=language.pitch0` and `n_pitches=len(PITCHES)` in `ModelConfig`. It's off by default, and checkpoints from this branch still load.
3. Check whether part attention earns its place (`part_attention=False`). That comparison never finished.
4. Then tune dropout and size. `d_model=256`, 4 layers and dropout 0.2 were starting guesses.
