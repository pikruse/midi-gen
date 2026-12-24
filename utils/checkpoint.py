"""Checkpoints carry their own settings and vocabulary, so nothing has to match by hand."""
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from model.model import LoopTransformer, ModelConfig
from utils.language import Language

# Some model_last.pt files hold their best loss as a numpy number, which torch won't load unless told it's safe.
NUMPY_NUMBER = [np.float64(0).__reduce__()[0], np.dtype, type(np.dtype("float64"))]


def build_model(config: ModelConfig, language: Language) -> LoopTransformer:
    return LoopTransformer(config, torch.tensor(language.traits()), torch.tensor(language.kinds_table()))


def save_checkpoint(path: Path, model: LoopTransformer, language: Language, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")  # a crash mid-save can't ruin the previous checkpoint
    torch.save({"kind": "loops", "model_config": model.config.to_dict(), "model_state": model.state_dict(),
                "language": language.state(), **extra}, partial)
    os.replace(partial, path)


def read_checkpoint(path: str) -> dict:
    with torch.serialization.safe_globals(NUMPY_NUMBER):
        checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if checkpoint.get("kind") != "loops":
        raise RuntimeError(f"{path} was made before the part-aware model. Use the better-training branch for it, or retrain.")
    return checkpoint


def load_model(checkpoint: dict) -> Tuple[LoopTransformer, Language]:
    language = Language.from_state(checkpoint["language"])
    model = build_model(ModelConfig(**checkpoint["model_config"]), language)
    model.load_state_dict(checkpoint["model_state"])
    return model, language
