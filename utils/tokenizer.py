"""REMI tokenizer plus control tokens (key, BPM, style, producer)."""
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import symusic
from miditok import REMI, TokenizerConfig

PITCH_RANGE = (12, 121)  # wider than the songs need, so transposing has room
BPM_STEP = 10

# A key token names a scale, so C major and A minor share one.
KEYS = ["C/Am", "Db/Bbm", "D/Bm", "Eb/Cm", "E/C#m", "F/Dm",
        "Gb/Ebm", "G/Em", "Ab/Fm", "A/F#m", "Bb/Gm", "B/G#m"]
MAJOR_SCALE = np.isin(np.arange(12), [0, 2, 4, 5, 7, 9, 11]).astype(float)
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _base_config() -> TokenizerConfig:
    """Every option that affects the vocabulary is set here, because miditok's defaults change between versions."""
    return TokenizerConfig(
        pitch_range=PITCH_RANGE,
        # 24 steps per beat covers both 1/32 notes and triplets. Notes can last up to 8 bars.
        beat_res={(0, 1): 24, (1, 4): 12, (4, 32): 2},
        num_velocities=16,
        special_tokens=["PAD", "BOS", "EOS"],
        use_velocities=True,
        use_chords=False,
        use_rests=False,
        use_tempos=False,
        use_time_signatures=False,
        use_sustain_pedals=False,
        use_pitch_bends=False,
        use_programs=False,
    )


def detect_key(pitches: Sequence[int]) -> int:
    """Return the scale (index into KEYS) that fits the notes best."""
    counts = np.bincount(np.asarray(pitches) % 12, minlength=12) / len(pitches)
    scores = []
    for k in range(12):
        in_scale = counts @ np.roll(MAJOR_SCALE, k)
        # Simple melodies fit several scales equally well, so typical key profiles break the tie.
        with np.errstate(invalid="ignore"):
            tie_break = max(
                np.corrcoef(counts, np.roll(MAJOR_PROFILE, k))[0, 1],
                np.corrcoef(counts, np.roll(MINOR_PROFILE, k - 3))[0, 1],
            )
        scores.append(round(in_scale, 2) * 10 + np.nan_to_num(tie_break))
    return int(np.argmax(scores))


def parse_key(text: str) -> int:
    """Turn "D#m", "dsharpmin", "Eb" or "F major" into an index into KEYS."""
    match = re.fullmatch(r"([a-g])(sharp|#|flat|b)?\s*(minor|min|m|major|maj)?", text.strip().lower())
    if not match:
        raise ValueError(f"Can't read key {text!r}. Try something like Cm, F#m or Eb.")
    note, accidental, quality = match.groups()
    pitch = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[note]
    pitch += {"sharp": 1, "#": 1, "flat": -1, "b": -1, None: 0}[accidental]
    if quality in ("minor", "min", "m"):
        pitch += 3
    return pitch % 12


class MidiTokenizer:
    """
    Sequence layout: BOS, control tokens, then REMI music tokens, then EOS.

    Control tokens sit after the REMI vocabulary, so REMI ids never move when
    you train on new styles or producers.
    """

    def __init__(self, styles: Sequence[str] = (), producers: Sequence[str] = ()):
        self.styles, self.producers = sorted(styles), sorted(producers)
        self.remi = REMI(_base_config())
        self.tokens: List[str] = [t for t, _ in sorted(self.remi.vocab.items(), key=lambda kv: kv[1])]
        self.n_music_tokens = len(self.tokens)
        self.tokens += [f"Producer_{p}" for p in self.producers]
        self.tokens += [f"Style_{s}" for s in self.styles]
        self.tokens += [f"BPM_{b}" for b in range(60, 221, BPM_STEP)]
        self.tokens += [f"Key_{k}" for k in KEYS]
        self.vocab: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}

        self.pad_id, self.bos_id, self.eos_id = (self.vocab[f"{t}_None"] for t in ("PAD", "BOS", "EOS"))
        self.bar_id = self.vocab["Bar_None"]
        self.first_position_id = self.vocab["Position_0"]
        self.n_positions = sum(t.startswith("Position_") for t in self.tokens)
        self.types = np.array([t.split("_")[0] for t in self.tokens])
        self.is_pitch = self.types == "Pitch"
        self.pitch_offset = self.vocab[f"Pitch_{PITCH_RANGE[0]}"] - PITCH_RANGE[0]

    def __len__(self) -> int:
        return len(self.tokens)

    # --- music ---
    def encode_track(self, track: symusic.Track, ticks_per_quarter: int) -> np.ndarray:
        """Tokenize one track as 4/4. Returns music tokens only (no BOS, controls or EOS)."""
        score = symusic.Score(ticks_per_quarter)
        score.tracks.append(track)
        encoded = self.remi.encode(score)
        return np.array(encoded[0].ids if encoded else [], dtype=np.int16)

    def decode(self, ids: Sequence[int], bpm: Optional[float] = None) -> symusic.Score:
        """Turn token ids back into a MIDI score. Control tokens are ignored."""
        music = [int(i) for i in ids if i < self.n_music_tokens and i not in (self.pad_id, self.bos_id, self.eos_id)]
        score = self.remi.decode([music])
        if bpm:
            score.tempos = symusic.core.TempoTickList([symusic.Tempo(0, bpm)])
        return score

    def pitches(self, ids: np.ndarray) -> np.ndarray:
        return ids[self.is_pitch[ids]] - self.pitch_offset

    def transpose(self, ids: np.ndarray, semitones: int) -> np.ndarray:
        out = ids.copy()
        out[self.is_pitch[ids]] += semitones
        return out

    # --- controls ---
    def control_ids(self, producers=(), styles=(), bpm: Optional[float] = None, key: Optional[int] = None) -> List[int]:
        """Control tokens in a fixed order. Styles and producers the model doesn't know are skipped."""
        names = [f"Producer_{p}" for p in sorted(producers)] + [f"Style_{s}" for s in sorted(styles)]
        if bpm is not None:
            names.append(f"BPM_{int(np.clip(round(bpm / BPM_STEP) * BPM_STEP, 60, 220))}")
        if key is not None:
            names.append(f"Key_{KEYS[key]}")
        return [self.vocab[n] for n in names if n in self.vocab]

    # --- grammar ---
    def allowed_next(self) -> np.ndarray:
        """[current, next] table of legal music transitions, so generation can't write broken notes."""
        follows = {
            "Bar": ["Bar", "Position", "EOS"],
            "Position": ["Pitch"],
            "Pitch": ["Velocity"],
            "Velocity": ["Duration"],
            "Duration": ["Pitch", "Position", "Bar", "EOS"],
            "EOS": ["EOS"],
        }
        table = np.zeros((len(self), len(self)), dtype=bool)
        for current in np.unique(self.types):
            # BOS and control tokens are always followed by the first bar.
            table[np.ix_(self.types == current, np.isin(self.types, follows.get(current, ["Bar"])))] = True
        return table

    # --- saving ---
    def state(self) -> dict:
        return {"styles": self.styles, "producers": self.producers, "tokens": self.tokens}

    @classmethod
    def from_state(cls, state: dict) -> "MidiTokenizer":
        tokenizer = cls(state["styles"], state["producers"])
        if tokenizer.tokens != state["tokens"]:
            raise RuntimeError("This checkpoint uses a different token vocabulary. "
                               "Install the versions in requirements.txt, or retrain.")
        return tokenizer
