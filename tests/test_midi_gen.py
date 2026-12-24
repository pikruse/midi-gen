import random

import numpy as np
import pytest
import symusic
import torch

from model.model import MidiTransformer, ModelConfig, musical_time
from utils.checkpoint import load_model, load_pretrained, read_checkpoint, save_checkpoint
from utils.dataset import MidiDataset, collate_fn, load_cache, load_songs, save_cache, split_songs
from utils.metadata import parse_filename
from utils.tokenizer import KEYS, MidiTokenizer, detect_key, parse_key

TPQ = 96


def make_track(notes, drums=False):
    track = symusic.Track(is_drum=drums)
    for beat, length, pitch in notes:
        track.notes.append(symusic.Note(round(beat * TPQ), round(length * TPQ), pitch, 100))
    return track


def write_midi(path, *tracks, bpm=150, time_signature=(4, 4)):
    score = symusic.Score(TPQ)
    score.tempos.append(symusic.Tempo(0, bpm))
    score.time_signatures.append(symusic.TimeSignature(0, *time_signature))
    for track in tracks:
        score.tracks.append(track)
    path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(path)


def melody(seed=0, bars=8, low=60):
    rng = random.Random(seed)
    return [(i / 2, 0.5, low + rng.choice([0, 2, 3, 5, 7, 8, 10, 12])) for i in range(bars * 8)]


def notes_of(score):
    return [(n.time / score.ticks_per_quarter, n.duration / score.ticks_per_quarter, n.pitch)
            for t in score.tracks for n in t.notes]


def tiny_model(tokenizer, **kwargs):
    torch.manual_seed(0)
    settings = dict(d_model=32, n_heads=2, n_layers=2, d_ff=64, bar_id=tokenizer.bar_id,
                    first_position_id=tokenizer.first_position_id, n_positions=tokenizer.n_positions)
    return MidiTransformer(ModelConfig(len(tokenizer), **{**settings, **kwargs})).eval()


# --- filenames ---
@pytest.mark.parametrize("name, bpm, styles, producers", [
    ("[digicore] addict 176 dsharpmin @prod_pk.mid", 176, ["digicore"], ["prod_pk"]),
    ("(young money) h4yden - money clean 159.mid", 159, ["young_money"], ["h4yden"]),
    ("M 10 142 prod pk.mid", 142, [], ["prod_pk"]),
    ("2016 140 prod pk .mid", 140, [], ["prod_pk"]),
    ("professor midi 1 140bpm.mid", 140, [], []),
    ("[2010s, fuituristic] x 163 pk.mid", 163, ["2010s", "futuristic"], ["prod_pk"]),
    ("[midi] myown @prod_pk.mid.mid", None, [], ["prod_pk"]),
    ("untitled.mid", None, [], []),
])
def test_filename(name, bpm, styles, producers):
    meta = parse_filename(name)
    assert (meta.bpm, meta.styles, meta.producers) == (bpm, styles, producers)


# --- tokenizer ---
@pytest.mark.parametrize("notes", [
    [(0, 16, 48), (16, 1, 60)],                               # 4-bar chord
    [(0, 1 / 3, 60), (1 / 3, 1 / 3, 62), (2 / 3, 1 / 3, 64)],  # triplets
    [(0, 0.125, 60), (0.125, 0.125, 60)],                     # 1/32 roll
])
def test_round_trip_keeps_timing(notes):
    tokenizer = MidiTokenizer()
    decoded = notes_of(tokenizer.decode(tokenizer.encode_track(make_track(notes), TPQ)))
    assert np.allclose(decoded, notes, atol=1e-3)


def test_transpose_moves_only_pitches():
    tokenizer = MidiTokenizer()
    ids = tokenizer.encode_track(make_track(melody()), TPQ)
    before, after = notes_of(tokenizer.decode(ids)), notes_of(tokenizer.decode(tokenizer.transpose(ids, -5)))
    assert [(t, d, p - 5) for t, d, p in before] == after


def test_keys():
    c_minor = np.array([60, 62, 63, 65, 67, 68, 70, 72, 60, 67])
    for shift in range(12):
        assert detect_key(c_minor + shift) == (parse_key("Cm") + shift) % 12
    assert parse_key("dsharpmin") == parse_key("D#m") == parse_key("Ebm") == parse_key("Gb")
    assert KEYS[parse_key("Am")] == "C/Am"
    with pytest.raises(ValueError):
        parse_key("H#")


# --- loading ---
def test_loads_every_track_and_subfolder_and_skips_bad_files(tmp_path):
    write_midi(tmp_path / "a" / "multi 150 pk.mid", make_track(melody(1)), make_track([(0, 16, 36), (16, 16, 38)]),
               make_track([(i, 0.25, 36) for i in range(32)], drums=True))
    write_midi(tmp_path / "a" / "b" / "UPPER 141 pk.MID", make_track(melody(2)))
    write_midi(tmp_path / "copy.midi", make_track(melody(2, low=65)))           # same song in another key
    write_midi(tmp_path / "gen3.mid", make_track(melody(3)))                    # model output
    write_midi(tmp_path / "gen_0 [glo] 150.mid", make_track(melody(6)))
    write_midi(tmp_path / "waltz.mid", make_track(melody(4)), time_signature=(3, 4))
    write_midi(tmp_path / "._ghost.mid", make_track(melody(5)))                 # macOS sidecar
    (tmp_path / "broken.mid").write_bytes(b"not a midi")

    songs = load_songs([str(tmp_path)])
    assert len(songs) == 2
    multi = next(s for s in songs if "multi" in s.name)
    pitches = MidiTokenizer().pitches(multi.ids)
    assert len(pitches) == 64 + 2 and 38 in pitches  # both melodic tracks, no drums
    assert len(load_songs([str(tmp_path)], tracks="split", exclude="")) == 4  # the 2-note bass is too short alone


def test_fl_default_tempo_is_not_trusted(tmp_path):
    write_midi(tmp_path / "untitled.mid", make_track(melody(1)), bpm=140)
    write_midi(tmp_path / "other.mid", make_track(melody(2)), bpm=163)
    assert {s.name: s.bpm and round(s.bpm) for s in load_songs([str(tmp_path)])} == {"untitled.mid": None, "other.mid": 163}


@pytest.fixture
def songs(tmp_path):
    for i in range(40):
        write_midi(tmp_path / "songs" / f"[glo] song {100 + i} pk.mid", make_track(melody(i)))
    return load_songs([str(tmp_path / "songs")])


def test_split_is_stable_as_songs_are_added(songs):
    _, few = split_songs(songs[:20], 30)
    _, many = split_songs(songs, 30)
    assert few and {s.uid for s in few} == {s.uid for s in many} & {s.uid for s in songs[:20]}


def test_prepared_file_round_trip(songs, tmp_path):
    save_cache(songs, str(tmp_path / "set.npz"))
    for a, b in zip(songs, load_cache(str(tmp_path / "set.npz"))):
        assert (a.uid, a.name, a.key, a.bpm, a.styles, a.producers) == (b.uid, b.name, b.key, b.bpm, b.styles, b.producers)
        assert np.array_equal(a.ids, b.ids)


# --- training examples ---
def test_key_control_follows_the_transposition(songs):
    tokenizer = MidiTokenizer(["glo"], ["prod_pk"])
    data = MidiDataset(songs, tokenizer, control_dropout=0)
    seen = set()
    for _ in range(30):
        inputs, _ = data[0]
        key = next(tokenizer.tokens[i] for i in inputs if tokenizer.types[i] == "Key")
        assert key == f"Key_{KEYS[detect_key(tokenizer.pitches(inputs.numpy()))]}"
        seen.add(key)
    assert len(seen) > 6


def test_controls_are_not_targets_and_only_real_endings_get_eos(songs):
    tokenizer = MidiTokenizer(["glo"], ["prod_pk"])
    inputs, targets = MidiDataset(songs, tokenizer, train=False)[0]
    assert [tokenizer.tokens[i].split("_")[0] for i in inputs[:6]] == ["BOS", "Producer", "Style", "BPM", "Key", "Bar"]
    assert targets[:4].tolist() == [0] * 4 and targets[4] == tokenizer.bar_id and targets[-1] == tokenizer.eos_id

    for train in (True, False):
        cropped = MidiDataset(songs, tokenizer, max_seq_len=64, train=train)
        for _ in range(20):
            inputs, targets = cropped[0]
            assert len(inputs) <= 64
            n_controls = sum(tokenizer.types[i] in ("Producer", "Style", "BPM", "Key") for i in inputs)
            assert inputs[1 + n_controls] == tokenizer.bar_id  # windows start on a bar line
            if targets[-1] == tokenizer.eos_id:
                tail = [i for i in inputs.tolist() if i < tokenizer.n_music_tokens][-10:]
                assert tail == songs[0].ids[-10:].tolist() or train  # transposed when training


# --- model ---
def test_model_never_sees_the_future_or_the_padding():
    model, x = tiny_model(MidiTokenizer()), torch.randint(3, 404, (1, 20))
    changed = x.clone()
    changed[0, 12:] = 0
    assert torch.allclose(model(x)[:, :12], model(changed)[:, :12], atol=1e-5)


def test_musical_time_matches_the_midi():
    tokenizer = MidiTokenizer()
    notes = [(0, 1, 60), (1.5, 1, 62), (4, 1, 64), (4, 1, 67), (13.25, 1, 65)]  # bar 3 is empty
    ids = torch.tensor(tokenizer.encode_track(make_track(notes), TPQ).astype(int))[None]
    steps, in_bar = musical_time(ids, tiny_model(tokenizer).config)
    is_pitch = torch.tensor(tokenizer.is_pitch)[ids]
    assert (steps[is_pitch] / 24).tolist() == [beat for beat, _, _ in notes]
    assert (in_bar[is_pitch] / 24).tolist() == [beat % 4 for beat, _, _ in notes]


def test_cached_generation_matches_full_forward():
    model, x = tiny_model(MidiTokenizer()), torch.randint(3, 404, (2, 20))
    _, caches = model._run(x[:, :8])
    for i in range(8, 20):
        logits, caches = model._run(x[:, :i + 1], caches)
        assert torch.allclose(logits[:, 0], model(x)[:, i], atol=1e-4)


def test_untrained_model_still_writes_legal_midi_of_the_right_length():
    tokenizer = MidiTokenizer()
    model = tiny_model(tokenizer)
    allowed = torch.tensor(tokenizer.allowed_next())
    out = model.generate(torch.full((6, 1), tokenizer.bos_id), allowed, tokenizer.eos_id, tokenizer.bar_id, bars=4)
    for ids in out.tolist():
        assert all(allowed[a, b] for a, b in zip(ids, ids[1:]))
        assert ids.count(tokenizer.bar_id) <= 4
        if ids[-1] == tokenizer.eos_id:
            assert ids.count(tokenizer.bar_id) == 4


def test_real_songs_follow_the_grammar(songs):
    tokenizer = MidiTokenizer(["glo"], ["prod_pk"])
    allowed = tokenizer.allowed_next()
    for song in songs:
        ids = [*tokenizer.control_ids(key=song.key), *song.ids, tokenizer.eos_id]
        assert all(allowed[a, b] for a, b in zip(ids, ids[1:]))


# --- checkpoints ---
def test_checkpoint_restores_any_model_size(tmp_path):
    tokenizer = MidiTokenizer(["glo"], ["h4yden"])
    model, x = tiny_model(tokenizer, max_seq_len=128), torch.randint(4, 100, (1, 20))
    save_checkpoint(tmp_path / "m.pt", model, tokenizer)
    loaded, loaded_tokenizer = load_model(read_checkpoint(tmp_path / "m.pt"))
    assert loaded_tokenizer.tokens == tokenizer.tokens
    assert torch.allclose(model(x), loaded.eval()(x))


def test_old_checkpoints_give_a_clear_error(tmp_path):
    torch.save({"model_state_dict": {}, "epoch": 3}, tmp_path / "old.pt")
    with pytest.raises(RuntimeError, match="old training script"):
        read_checkpoint(tmp_path / "old.pt")


def test_fine_tuning_keeps_shared_tokens_and_adds_new_ones(tmp_path):
    pretrained, before = MidiTokenizer(), torch.randint(4, 100, (1, 20))
    model = tiny_model(pretrained)
    save_checkpoint(tmp_path / "p.pt", model, pretrained)
    tokenizer = MidiTokenizer(["glo", "ken"], ["prod_pk"])
    tuned = load_pretrained(read_checkpoint(tmp_path / "p.pt"), tokenizer, dropout=0.0, max_seq_len=2048).eval()
    assert tuned.config.max_seq_len == 2048
    for token in ("Pitch_60", "Key_C/Am", "BPM_140"):
        assert torch.equal(tuned.embedding.weight[tokenizer.vocab[token]], model.embedding.weight[pretrained.vocab[token]])
    n = pretrained.n_music_tokens
    assert torch.allclose(tuned(before)[..., :n], model(before)[..., :n], atol=1e-5)


def test_can_learn(songs):
    """The model must be able to memorize two songs, or something is wrong with the targets or the masking."""
    tokenizer = MidiTokenizer()
    torch.manual_seed(0)
    model = tiny_model(tokenizer, d_model=128, n_heads=4, d_ff=256, dropout=0.0).train()
    inputs, targets = collate_fn([MidiDataset(songs, tokenizer, max_seq_len=128, train=False)[i] for i in range(2)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(model(inputs).transpose(1, 2), targets, ignore_index=0)
        optimizer.zero_grad(), loss.backward(), optimizer.step()
    assert loss.item() < 0.3
