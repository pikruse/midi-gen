import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import EIGHTH, example_loop, example_parts, write_midi
from model.model import ModelConfig
from scripts.generate import parse_key, parse_levels
from utils import compose
from utils.checkpoint import build_model, load_model, read_checkpoint, save_checkpoint
from utils.compose import Plan, write_loops
from utils.dataset import LoopDataset, SongSampler, collate
from utils.feel import distance, measure, summarize, variety
from utils.language import (BAR_START, BEAT_RHYTHM, KINDS, PART, PITCH, PITCHES, STACK, Language, Scribe, Slot, busyness, to_c)
from utils.loops import save_loops
from utils.parts import BAR, KEYS, in_key
from utils.preview import COLORS, draw

LOOPS = [example_loop(i, shift=i % 12 - 5) for i in range(24)]
LANGUAGE = Language.from_loops(LOOPS)
INTERVALS = dict(intervals=True, first_pitch=LANGUAGE.pitch0, n_pitches=len(PITCHES))


def tiny_model(**kwargs):
    torch.manual_seed(0)
    model = build_model(ModelConfig(len(LANGUAGE), **{**dict(d_model=32, n_heads=2, n_layers=2, dropout=0.0), **kwargs}), LANGUAGE).eval()
    if model.config.intervals:  # these start at zero, where mistakes in them wouldn't show
        for layer in (model.interval, model.again):
            torch.nn.init.normal_(layer.weight, std=0.1)
    return model


def write(tokens):
    scribe = Scribe(LANGUAGE)
    for token in tokens:
        assert scribe.legal()[token] or token == LANGUAGE.bos or token >= LANGUAGE.control0
        scribe.put(token)
    return scribe


# --- language ---
@pytest.mark.parametrize("loop", LOOPS[:12], ids=lambda l: KEYS[l.key])
def test_round_trip_in_every_key(loop):
    tokens = [LANGUAGE.bos] + [t for name, notes in loop.named_parts() for t in LANGUAGE.encode_part(name, notes, loop.key)]
    assert write(tokens).notes(loop.key) == loop.named_parts()


def test_repeated_bars_become_copies_and_keys_look_alike():
    loop = LOOPS[0]
    names = [LANGUAGE.tokens[t] for t in LANGUAGE.encode_part("bass", loop.bass, loop.key)]
    assert names[-6:] == ["Copy_1" if loop.bass[0][2] == loop.bass[2][2] else "Copy_2"] * 6
    here, there = example_loop(0), example_loop(0, shift=2)
    assert LANGUAGE.encode_part("lead", here.lines[0], here.key) == LANGUAGE.encode_part("lead", there.lines[0], there.key)


def test_unusual_rhythms_and_lengths_round_to_the_nearest():
    odd = [(0, 11, 60), (13, 10, 62), (24, 23, 63), (96, 700, 65)]
    lang = Language([(), (0,), (0, 12), (12,), (0, 6, 12)], LANGUAGE.busy_limits)
    scribe = Scribe(lang)
    for token in [lang.bos] + lang.encode_part("lead", odd, 3):
        scribe.put(token)
    assert scribe.notes(3) == [("lead", [(0, 12, 60), (12, 12, 62), (24, 24, 63), (96, 672, 65)])]


def test_scribe_knows_what_else_is_playing():
    loop, lang = example_loop(1), LANGUAGE
    scribe = write([lang.bos] + lang.encode_part("bass", loop.bass, 3) + lang.encode_part("chords", loop.chords, 3))
    seen = {}
    for token in lang.encode_part("lead", loop.lines[0], 3):
        slot = scribe.slot()
        seen.setdefault((slot.kind, slot.bar, slot.step), slot)
        scribe.put(token)

    # At the first chord hit after beat 1 of bar 2, the harmony is the chord plus the held bass.
    at = seen[PITCH, 1, 24]
    playing = {(p + to_c(3)) % 12 for s, l, p in loop.bass + loop.chords if s <= BAR + 24 < s + l}
    assert {i for i in range(12) if at.harmony >> i & 1} == playing
    assert lang.tokens[at.bass] == f"Pitch_{next(p for s, l, p in loop.bass if s <= BAR + 24 < s + l) + to_c(3)}"
    # Choosing rhythm, it sees the other parts' rhythm in the same beat and its own from the bar before.
    beat = seen[BEAT_RHYTHM, 1, 24]
    assert (lang.tokens[beat.chords], lang.tokens[beat.back1]) == ("Beat_12", "Beat_0")
    assert at.back1 and lang.tokens[at.back1] == f"Pitch_{loop.lines[0][1][2] + to_c(3)}"


def test_busy_levels_rise_with_movement():
    held, moving = [(b * BAR, BAR, 40) for b in range(8)], [(i * EIGHTH, 6, 40) for i in range(64)]
    assert busyness(held) == 1 and busyness(moving) == 8
    assert LANGUAGE.busy_level("bass", held) <= LANGUAGE.busy_level("bass", moving) == 3


# --- dataset ---
def test_examples_line_up():
    data = LoopDataset(LOOPS, LANGUAGE, train=False)
    tokens, slots, targets = data[1]
    n_controls = sum(t == LANGUAGE.bos or t >= LANGUAGE.control0 for t in tokens.tolist())
    assert (targets[:n_controls - 1] == 0).all() and (targets[n_controls - 1:] != 0).all()
    assert targets[-1] == LANGUAGE.eos and (tokens[n_controls:] == targets[n_controls - 1:-1]).all()
    table = LANGUAGE.kinds_table()
    assert all(table[k, t] for k, t in zip(slots[n_controls - 1:, 0], targets[n_controls - 1:]))


def test_batches_come_in_a_few_lengths():
    data = LoopDataset(LOOPS, LANGUAGE, train=False)
    tokens, slots, targets = collate([data[0], data[1]])
    assert tokens.shape[1] % 64 == 0 and tokens.shape == targets.shape == slots.shape[:2]
    for i in (0, 1):
        own = data[i][0]
        assert (tokens[i, :len(own)] == own).all() and not tokens[i, len(own):].any() and not targets[i, len(own):].any()


def test_training_shuffles_parts_without_teaching_the_order():
    data = LoopDataset(LOOPS, LANGUAGE, shuffle_parts=1.0)
    firsts = set()
    for _ in range(40):
        tokens, slots, targets = data[0]
        firsts.add(next(t for t in tokens.tolist() if LANGUAGE.part0 <= t < LANGUAGE.busy0))
        assert (targets[slots[:, 0] == PART] == 0).all()
    assert len(firsts) == 4


def test_songs_with_many_versions_dont_take_over():
    loops = [example_loop(0) for _ in range(30)] + LOOPS[1:]
    batches = list(SongSampler(LoopDataset(loops, LANGUAGE), 4, per_song=3))
    chosen = [i for b in batches for i in b]
    assert sum(i < 30 for i in chosen) == 3 and len(chosen) == 3 + 23


def test_famous_songs_give_one_loop_each_and_dont_say_what_comes_next():
    pop = [example_loop(i, song=99, source="pop") for i in range(6)]
    data = LoopDataset(LOOPS + pop, LANGUAGE, shuffle_parts=0)
    chosen = [i for b in SongSampler(data, 4) for i in b]
    assert sum(i >= len(LOOPS) for i in chosen) == 1 and len(chosen) == len(LOOPS) + 1
    for i, taught in ((0, True), (len(LOOPS), False)):
        _, slots, targets = data[i]
        assert bool((targets[slots[:, 0] == PART] != 0).any()) == taught and (targets[slots[:, 0] == PITCH] != 0).all()


# --- model ---
@pytest.mark.parametrize("options", [{}, INTERVALS], ids=["plain", "intervals"])
def test_model_never_sees_the_future_or_the_padding(options):
    model = tiny_model(**options)
    tokens, slots, _ = collate([LoopDataset(LOOPS, LANGUAGE, train=False)[0]])
    changed, changed_slots = tokens.clone(), slots.clone()
    changed[0, 50:], changed_slots[0, 50:] = 0, 0
    assert torch.allclose(model(tokens, slots)[0][:, :50], model(changed, changed_slots)[0][:, :50], atol=1e-4)


@pytest.mark.parametrize("options", [{}, INTERVALS], ids=["plain", "intervals"])
def test_writing_step_by_step_matches_a_full_pass(options):
    model = tiny_model(**options)
    tokens, slots, _ = collate([LoopDataset(LOOPS, LANGUAGE, train=False)[i] for i in (0, 1)])
    full = model(tokens, slots)[0]
    _, caches = model(tokens[:, :30], slots[:, :30])
    for t in range(31, 60):
        logits, caches = model(tokens[:, :t], slots[:, :t], caches)
        assert torch.allclose(logits[:, 0], full[:, t - 1], atol=1e-3)


def test_intervals_follow_the_notes_around():
    """A liking for "a fifth above the bass" must favor that note, wherever the bass is."""
    model, bass_column = tiny_model(**INTERVALS), 3  # after the three looks back
    for layer in (model.interval, model.again):
        torch.nn.init.zeros_(layer.weight), torch.nn.init.zeros_(layer.bias)
    before = lambda *slot: model(torch.tensor([[LANGUAGE.bos]]), torch.tensor([[slot]]))[0][0, 0]
    for bass in (40, 45):
        slot = Slot(PITCH, 3, 0, 0, 0, 0, 0, 0, 0, 0, LANGUAGE.pitch0 + bass - PITCHES[0], 0, 0, 0)
        torch.nn.init.zeros_(model.interval.bias)
        plain = before(*slot)
        with torch.no_grad():
            model.interval.bias.view(7, -1)[bass_column, 24 + 7] = 5.0
        lift = before(*slot) - plain
        assert lift.argmax() == LANGUAGE.pitch0 + bass + 7 - PITCHES[0] and (lift > 1).sum() == 1


def test_an_untrained_model_still_writes_what_was_asked():
    model, lang = tiny_model(), LANGUAGE
    torch.manual_seed(0)
    plans = [Plan(["bass", "chords", "lead"], busy={"bass": 4}), Plan(["lead", "counter", "counter"]), Plan(None)]
    first, second, free = write_loops(model, lang, plans)
    assert [name for name, _ in first.parts] == ["bass", "chords", "lead"]
    assert [name for name, _ in second.parts] == ["lead", "counter", "counter"]
    for scribe in (first, second, free):
        assert scribe.done and all(len(bars) == 8 for _, bars in scribe.parts)
        for key in (0, 3, 8):
            notes = [n for _, part in scribe.notes(key) for n in part]
            assert in_key(notes, key) == 1  # locked to the key even with random weights
            assert all(0 <= s and s + l <= 8 * BAR and l > 0 for s, l, _ in notes)
    assert all(len({s for s, _, _ in part}) == len(part) for name, part in first.notes(0) if name == "lead")  # one note at a time


def test_the_cutoff_is_for_notes_not_rhythms():
    def choices(top_p):
        torch.manual_seed(2)
        bars = [bar for s in write_loops(tiny_model(), LANGUAGE, [Plan(["lead"])] * 8, top_p=top_p) for _, bars in s.parts for bar in bars]
        return len({tuple(bar["rhythm"]) for bar in bars}), len({p for bar in bars for pitches, _ in bar["hits"].values() for p in pitches})

    (rhythms, pitches), (strict_rhythms, strict_pitches) = choices(1.0), choices(0.0)
    assert strict_rhythms > rhythms / 2 > 5 and strict_pitches < pitches / 2


def test_vary_stops_a_part_from_copying_itself():
    def copies(**vary):
        torch.manual_seed(1)
        scribes = write_loops(tiny_model(), LANGUAGE, [Plan(["bass", "lead"], vary=vary)] * 8)
        return {name: sum(any(bar["hits"] is earlier["hits"] for earlier in bars[:i])
                          for scribe in scribes for part, bars in scribe.parts if part == name for i, bar in enumerate(bars))
                for name in ("bass", "lead")}

    often, never = copies(bass=-4, lead=-4), copies(bass=100, lead=-4)  # below zero, so an untrained model copies a lot
    assert often["bass"] > 10 and never["bass"] == 0 and never["lead"] > 10


def test_your_parts_are_kept_exactly():
    model, lang, loop = tiny_model(), LANGUAGE, example_loop(2)
    keep = [(name, lang.encode_part(name, notes, loop.key)) for name, notes in loop.named_parts()[1:3]]
    scribe, = write_loops(model, lang, [Plan(["bass"], keep=keep)])
    written = scribe.notes(loop.key)
    assert written[:2] == loop.named_parts()[1:3] and [name for name, _ in written] == ["chords", "lead", "bass"]


def test_continuing_from_the_first_bars():
    model, lang, loop = tiny_model(), LANGUAGE, example_loop(5)
    openings = {name: lang.encode_part(name, notes, loop.key) for name, notes in loop.named_parts()}
    scribe, = write_loops(model, lang, [Plan(["bass", "lead"], openings=openings, opening_bars=2)])
    for name, notes in scribe.notes(loop.key):
        mine = dict(loop.named_parts())[name]
        assert [n for n in notes if n[0] < 2 * BAR] == [n for n in mine if n[0] < 2 * BAR]


@pytest.mark.parametrize("options", [{}, INTERVALS], ids=["plain", "intervals"])
def test_checkpoints_restore_the_model_and_reject_old_ones(tmp_path, options):
    model = tiny_model(d_model=48, **options)
    save_checkpoint(tmp_path / "m.pt", model, LANGUAGE)
    loaded, language = load_model(read_checkpoint(tmp_path / "m.pt"))
    tokens, slots, _ = collate([LoopDataset(LOOPS, LANGUAGE, train=False)[0]])
    assert language.tokens == LANGUAGE.tokens
    assert torch.allclose(model(tokens, slots)[0], loaded.eval()(tokens, slots)[0])
    torch.save({"model_config": {}, "tokenizer": {}}, tmp_path / "old.pt")
    with pytest.raises(RuntimeError, match="before the part-aware model"):
        read_checkpoint(tmp_path / "old.pt")


def test_checkpoints_may_hold_numpy_numbers(tmp_path):
    save_checkpoint(tmp_path / "m.pt", tiny_model(), LANGUAGE, best=np.float64(1.5))
    assert read_checkpoint(tmp_path / "m.pt")["best"] == 1.5


def test_a_stopped_run_can_continue(tmp_path):
    save_loops([example_loop(i, shift=i % 12 - 5, held_out=i % 6 == 0) for i in range(24)], tmp_path / "loops.jsonl.gz")
    script = Path(__file__).resolve().parent.parent / "scripts" / "train.py"

    def train(*args):
        command = [sys.executable, script, "--data", tmp_path / "loops.jsonl.gz", "--out_dir", tmp_path, "--device", "cpu", "--d_model", 32,
                   "--n_layers", 1, "--sample_every", 2, "--no_wandb", *args]
        result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout

    # Other people's loops are learned from, but never measured on, and their rhythms don't join the vocabulary.
    save_loops([example_loop(i, song=100 + i, lines=[[(b * BAR + 1, 5, 60 + b) for b in range(8)]]) for i in range(5)], tmp_path / "others.jsonl.gz")
    save_loops([example_loop(i, song=100 + i, source="pop") for i in range(3)], tmp_path / "pop.jsonl.gz")  # its song numbers clash with the others'
    first = train("--epochs", 1, "--intervals", "--extra_data", tmp_path / "others.jsonl.gz", tmp_path / "pop.jsonl.gz")
    assert "Training on 20 loops" in first and "holding out 4 songs" in first
    assert "Also learning from 8 loops by other people, from 8 songs. 3 are from 3 famous songs" in first
    assert [1] not in torch.load(tmp_path / "model_last.pt", weights_only=True)["language"]["rhythms"]
    assert type(torch.load(tmp_path / "model_last.pt", weights_only=True)["best"]) is float
    again = train("--epochs", 2, "--resume", tmp_path / "model_last.pt")
    assert "Resuming after epoch 1" in again and "epoch   2" in again and "epoch   1" not in again
    assert len(list((tmp_path / "samples" / "epoch 2").glob("gen_*.mid"))) == 4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="only Mac GPUs pile up memory")
def test_writing_on_a_mac_gives_memory_back(monkeypatch):
    monkeypatch.setattr(compose, "SPARE_MEMORY", 50 * 2 ** 20)
    model, held = tiny_model(d_model=256).to("mps"), []  # small caches get reused, so it has to be wide
    model.register_forward_hook(lambda *_: held.append(torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory()))
    torch.mps.empty_cache()
    write_loops(model, LANGUAGE, [Plan(["bass", "chords", "lead"])] * 8)
    assert max(held) < 150 * 2 ** 20


def test_can_learn():
    """It must be able to memorize two loops, or something is wrong with the targets or the masking."""
    model = tiny_model(d_model=96, n_heads=4).train()
    tokens, slots, targets = collate([LoopDataset(LOOPS, LANGUAGE, train=False)[i] for i in (0, 1)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(120):
        loss = torch.nn.functional.cross_entropy(model(tokens, slots)[0].transpose(1, 2), targets, ignore_index=0)
        optimizer.zero_grad(), loss.backward(), optimizer.step()
    assert loss.item() < 0.15


# --- measuring and options ---
def test_feel_notices_a_wrong_key_and_a_jumpy_bass():
    parts = example_parts(1)
    good = measure(list(parts.items()), 3)
    assert good["in key"] == 1 and good["bass/hits per bar"] == 2 and good["lead/syncopated"] == 0
    bad = dict(parts, lead=[(s + 6, l, p + 1) for s, l, p in parts["lead"]], bass=[(s, l, p + 12 * (i % 2)) for i, (s, l, p) in enumerate(parts["bass"])])
    worse = measure(list(bad.items()), 3)
    assert worse["lead/in key"] < 0.7 and worse["lead/syncopated"] == 1 and worse["bass/big jumps"] > 0.5
    real = summarize([measure(l.named_parts(), l.key) for l in LOOPS])
    assert distance(real, real) == 0 < distance(summarize([worse]), real)


def test_drawings_show_every_repeated_note():
    color = [int(COLORS["bass"][i:i + 2], 16) for i in (1, 3, 5)]
    for length in (EIGHTH, EIGHTH // 2, EIGHTH // 4):
        image = np.array(draw([("bass", [(i * length, length, 40) for i in range(8 * BAR // length)])]))
        drawn = (image[18:] == color).all(-1).any(0).astype(int)  # the title takes the top 18 rows
        assert (np.diff(np.r_[0, drawn]) == 1).sum() == 8 * BAR // length


def test_variety_counts_changes_in_a_part():
    bass = [(bar * BAR, BAR, 40 + bar % 2) for bar in range(8)]
    same, changed = variety([("bass", bass)]), variety([("bass", bass[:-1] + [(7 * BAR, BAR, 45)])])
    assert same == {"bass/bars that are new": 1 / 7, "bass/second half repeats": 1, "bass/different notes": 2}
    assert changed == {"bass/bars that are new": 2 / 7, "bass/second half repeats": 0, "bass/different notes": 3}
    assert variety([("lead", bass)]) == {}
    assert variety([("bass", bass + [(8 * BAR, 6, 50)])]) == same  # a late note that rounded into bar 9


def test_options():
    assert parse_key("dsharpmin") == parse_key("D#m") == parse_key("Ebm") == parse_key("Gb")
    assert KEYS[parse_key("Am")] == "C/Am"
    assert parse_levels(["bass=4", "lead=2"]) == {"bass": 4, "lead": 2}
    for wrong in (["bass=9"], ["drums=2"], ["bass"]):
        with pytest.raises(SystemExit):
            parse_levels(wrong)
