import io
import random
import tarfile
import zipfile

import pytest

from helpers import BAR, EIGHTH, example_loop, example_parts, make_flp, write_midi
from scripts.get_pop import unpack
from scripts.prepare import DEFAULT_EXCLUDE
from utils.flp import PLUGIN, SAMPLER, find_projects, read_project
from utils.loops import (as_pop, collect, group_versions, has_varied_bass, hold_out, load_loops, loops_from_midi, loops_from_project,
                         only_others, save_loops, to_score)
from utils.metadata import parse_filename, parse_title
from utils.parts import assemble, detect_key, split_voices


@pytest.mark.parametrize("name, bpm, styles, producers", [
    ("[digicore] addict 176 dsharpmin @prod_pk.mid", 176, ["digicore"], ["prod_pk"]),
    ("(young money) h4yden - money clean 159.mid", 159, ["young_money"], ["h4yden"]),
    ("M 10 142 prod pk.mid", 142, [], ["prod_pk"]),
    ("2016 140 prod pk .mid", 140, [], ["prod_pk"]),
    ("[midi] myown @prod_pk.mid.mid", None, [], ["prod_pk"]),
    ("untitled.mid", None, [], []),
])
def test_filenames(name, bpm, styles, producers):
    meta = parse_filename(name)
    assert (meta.bpm, meta.styles, meta.producers) == (bpm, styles, producers)


# --- telling parts apart ---
@pytest.mark.parametrize("shift", [0, 3, -4])
def test_splits_a_one_track_loop(shift):
    parts = example_parts(1, shift)
    found = split_voices([n for notes in parts.values() for n in notes])
    assert found.bass == sorted(parts["bass"])
    assert found.chords == sorted(parts["chords"])
    assert found.lines == [sorted(parts["lead"]), sorted(parts["counter"])]
    assert detect_key([n[2] for notes in parts.values() for n in notes]) == (3 + shift) % 12


def test_separate_tracks_get_the_right_names_whatever_their_order():
    parts = example_parts(2)
    found, _ = assemble([parts["lead"], parts["chords"], parts["counter"], parts["bass"]])
    assert (found.bass, found.chords, found.lines) == (parts["bass"], parts["chords"], [parts["lead"], parts["counter"]])


def test_layers_and_out_of_key_tracks_are_dropped():
    parts = example_parts(2)
    doubled = [(s, l, p + 12) for s, l, p in parts["lead"]]
    wrong_key = [(s, l, p + 1) for s, l, p in parts["counter"]]
    found, _ = assemble([parts["bass"], parts["chords"], parts["lead"], doubled, wrong_key])
    assert found.lines == [parts["lead"]]


# --- files ---
def test_reads_every_melodic_track_and_repeats_short_loops(tmp_path):
    parts = {k: [n for n in v if n[0] < 4 * BAR] for k, v in example_parts(3).items() if k != "counter"}
    late = [[(s + 2 * BAR, l, p) for s, l, p in notes] for notes in parts.values()]  # two empty bars first
    write_midi(tmp_path / "[glo] x 163 pk.mid", *late, drums=[(i * EIGHTH, 3, 36) for i in range(64)])
    loop, = loops_from_midi(tmp_path / "[glo] x 163 pk.mid")
    assert loop.bass == parts["bass"] + [(s + 4 * BAR, l, p) for s, l, p in parts["bass"]]
    assert [name for name, _ in loop.named_parts()] == ["bass", "chords", "lead"]
    assert (loop.bpm, loop.styles, loop.producers) == (163, ["glo"], ["prod_pk"])


def test_reads_projects_by_their_playlist(tmp_path):
    parts = example_parts(4)
    kick = [(i * 24, 6, 60) for i in range(32)]
    chops = [(i * 24, 12, 60 + i % 7) for i in range(32)]
    channels = [("Serum 2", PLUGIN, parts["bass"]), ("ZENOLOGY", PLUGIN, parts["chords"]), ("Serum 2 #2", PLUGIN, parts["lead"]),
                ("! berry kick", SAMPLER, kick), ("Fruity slicer", PLUGIN, chops), ("Hive", PLUGIN, parts["counter"])]
    clips = [(1, 0, 8, False), (2, 0, 8, False), (3, 0, 8, False), (4, 0, 8, False), (5, 0, 8, False), (6, 0, 8, True),
             (1, 8, 8, False), (6, 8, 8, False)]
    (tmp_path / "song 171 prod pk.flp").write_bytes(make_flp(channels, clips, tempo=171))
    with zipfile.ZipFile(tmp_path / "zipped.zip", "w") as z:
        z.writestr("inner.flp", make_flp(channels, clips))
    found = list(find_projects([str(tmp_path)]))
    assert [path.split("/")[-1] for path, _ in found] == ["song 171 prod pk.flp", "inner.flp"]

    project = read_project(found[0][1], found[0][0])
    assert project.tempo == 171 and project.channels[1].name == "ZENOLOGY" and len(project.clips) == 7
    first, second = loops_from_project(project)
    assert (first.bass, first.chords, first.lines) == (parts["bass"], parts["chords"], [parts["lead"]])  # the muted clip stays out
    assert second.bass == parts["bass"] and second.lines[0] == parts["counter"]
    assert first.bpm == 171


def test_unarranged_projects_put_their_patterns_together():
    parts = example_parts(5)
    project = read_project(make_flp([(f"Serum {i}", PLUGIN, notes) for i, notes in enumerate(parts.values())], []))
    loop, = loops_from_project(project)
    assert [name for name, _ in loop.named_parts()] == ["bass", "chords", "lead", "counter"]


def test_collect_skips_junk_and_survives_broken_files(tmp_path):
    everything = [n for notes in example_parts(1).values() for n in notes]
    write_midi(tmp_path / "a" / "one.mid", everything)
    write_midi(tmp_path / "copy.MIDI", everything)
    write_midi(tmp_path / "gen_0 glo.mid", [n for notes in example_parts(7).values() for n in notes])
    write_midi(tmp_path / "waltz.mid", everything, time_signature=(3, 4))
    (tmp_path / "broken.mid").write_bytes(b"not a midi")
    (tmp_path / "broken.flp").write_bytes(b"not a project at all")
    (tmp_path / "broken.zip").write_bytes(b"not a zip")
    assert len(collect([str(tmp_path)], DEFAULT_EXCLUDE)) == 1


def test_transposed_patches_are_dropped_but_outside_notes_are_not():
    parts = example_parts(2)
    dominant = [(s, l, p) for bar in range(8) for i in (0, 4, 7) for s, l, p in [(bar * BAR, 48, (55 if bar % 2 else 48) + (i if bar % 2 else (0, 3, 7)[(0, 4, 7).index(i)]))]]
    found, _ = assemble([parts["bass"], dominant, parts["lead"]])  # Cm to G major has a B natural in it
    assert found.chords == sorted(dominant)


# --- versions and the split ---
@pytest.mark.parametrize("name, title", [
    ("[glo] Let Go 140 prod pk (autosaved on 21-12-26).flp", "letgo"), ("(young money) h4yden - money clean 159.mid", "moneyclean"),
    ("KnewIt 138 prod pk, emogi_2", "knewit"), ("untitled (autosaved).flp", ""), ("1 @prod_pk.mid", ""),
])
def test_titles(name, title):
    assert parse_title(name) == title


def test_versions_of_a_song_stay_on_one_side_of_the_split():
    def song(i, shift=0, **kwargs):
        rng = random.Random(i)
        tune = [(s * EIGHTH, EIGHTH, 72 + shift + rng.choice([0, 2, 3, 5, 7, 8, 10])) for s in sorted(rng.sample(range(64), 40))]
        return example_loop(i, bass=[], chords=[], lines=[tune], **{"uid": f"{i * 0x7ffffff:08x}", **kwargs})

    loops = [song(i) for i in range(30)]
    remix = song(3, shift=5, uid="ffffffff", source="flp", path="3.flp", name="untitled")  # another key, cut short
    remix.lines = [remix.lines[0][:25]]
    group_versions(loops + [remix])
    assert remix.song == loops[3].song
    assert len({l.song for l in loops}) == 30
    hold_out(loops + [remix], 30)
    assert remix.held_out == loops[3].held_out
    before = {l.name: l.held_out for l in loops}
    assert 0 < sum(before.values()) < 30
    few = [song(i) for i in range(12)]
    group_versions(few), hold_out(few, 30)
    assert all(before[l.name] == l.held_out for l in few)  # adding songs later doesn't move old ones


def test_saving_and_exporting(tmp_path):
    loops = [example_loop(1), example_loop(2)]
    save_loops(loops, tmp_path / "loops.jsonl.gz")
    assert load_loops(tmp_path / "loops.jsonl.gz") == loops
    score = to_score(loops[0].named_parts(), 163)
    assert [t.name for t in score.tracks] == ["Bass", "Chords", "Lead", "Counter"]
    assert round(score.tempos[0].qpm) == 163


def test_other_peoples_loops_leave_out_drums_and_your_songs():
    yours = [example_loop(i) for i in range(3)]
    theirs = [example_loop(10 + i, song=0, path=path) for i, path in enumerate(
        ["others/some drumkit/chatter.mid", "others/pack/Drum MIDI/idea.mid", "others/pack/hh12.mid", "others/hatch.mid"])]
    yours_again = example_loop(1, shift=5, path="others/your song in another key.mid")
    kept = only_others(theirs + [yours_again], yours)
    assert [l.path for l in kept] == ["others/some drumkit/chatter.mid", "others/hatch.mid"]
    assert not any("prod_pk" in l.producers for l in kept) and yours[0].producers == ["prod_pk"]


def test_basslines_from_famous_songs():
    def song(change=lambda bar, notes: notes, **kwargs):
        """A walking bass on A and F. The key is C major / A minor."""
        bars = [change(bar, [45, 52, 45, 43] if bar % 2 == 0 else [41, 45, 48, 40]) for bar in range(8)]
        bass = [(bar * BAR + i * 2 * EIGHTH, EIGHTH, p) for bar, notes in enumerate(bars) for i, p in enumerate(notes)]
        return example_loop(3, **{**dict(shift=-3, bass=bass), **kwargs})

    ending = lambda bar, notes: [41, 40, 38, 40] if bar == 7 else notes
    assert has_varied_bass(song(ending))
    assert not has_varied_bass(song())                                                              # the second half is the same
    assert not has_varied_bass(song(lambda bar, notes: [n + 3 for n in notes] if bar >= 4 else notes))      # or a different bassline
    assert not has_varied_bass(song(lambda bar, notes: ending(bar, notes[:1] * 4)))                 # hammers one note
    assert not has_varied_bass(song(lambda bar, notes: ending(bar, [48, 45, 48, 43])))              # sits on C, so it sounds major
    assert not has_varied_bass(song(ending, chords=[]))

    kept = as_pop(song(ending))
    assert kept.source == "pop" and [name for name, _ in kept.named_parts()] == ["bass", "chords", "lead"]


def test_collecting_famous_songs(tmp_path):
    def add(tar, name, size, start=b"MThd"):
        file = tarfile.TarInfo(name)
        file.size = size
        tar.addfile(file, io.BytesIO(start.ljust(size, b"x")))

    with tarfile.open(tmp_path / "songs.tar.gz", "w:gz") as tar:
        for name, size in (("ABBA/Waterloo.mid", 6000), ("ABBA/Waterloo.1.mid", 9000), ("ABBA/Waterloo.2.mid", 7000), ("ABBA/SOS (live).mid", 6000),
                           ("Someone Else/Song.mid", 6000), ("ABBA/tiny.mid", 100), ("ABBA/../../escape.mid", 6000)):
            add(tar, f"clean_midi/{name}", size)
        add(tar, "clean_midi/ABBA/Not music.mid", 6000, b"<html>")
    unpack(tmp_path / "songs.tar.gz", tmp_path / "out", ["abba"])
    assert {f.name: f.stat().st_size for f in (tmp_path / "out").iterdir()} == {
        "ABBA - waterloo~0.mid": 9000, "ABBA - waterloo~1.mid": 7000, "ABBA - sos~0.mid": 6000}  # the two fullest versions
    assert not list(tmp_path.glob("escape*"))
