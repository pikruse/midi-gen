"""Checkpoints carry their own model settings and vocabulary, so nothing has to match by hand."""
import os
from pathlib import Path
from typing import Tuple

import torch

from model.model import MidiTransformer, ModelConfig
from utils.tokenizer import MidiTokenizer


def save_checkpoint(path: Path, model: MidiTransformer, tokenizer: MidiTokenizer, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")  # a crash mid-save can't ruin the previous checkpoint
    torch.save({
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "tokenizer": tokenizer.state(),
        **extra,
    }, partial)
    os.replace(partial, path)


def read_checkpoint(path: str) -> dict:
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if "model_config" not in checkpoint:
        raise RuntimeError(f"{path} was saved by the old training script, whose model no longer exists. Retrain to use it.")
    return checkpoint


def load_model(checkpoint: dict) -> Tuple[MidiTransformer, MidiTokenizer]:
    model = MidiTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    return model, MidiTokenizer.from_state(checkpoint["tokenizer"])


def load_pretrained(checkpoint: dict, tokenizer: MidiTokenizer, dropout: float, max_seq_len: int) -> MidiTransformer:
    """
    Start a new model from a pretrained one. The vocabularies may differ in styles
    and producers: tokens both have keep their weights, new ones start fresh. The
    length limit may differ too, since positions are computed rather than learned.
    """
    config = ModelConfig(**{**checkpoint["model_config"], "vocab_size": len(tokenizer), "dropout": dropout,
                            "max_seq_len": max_seq_len})
    model = MidiTransformer(config)
    state = dict(checkpoint["model_state"])
    old_rows = {token: i for i, token in enumerate(checkpoint["tokenizer"]["tokens"])}
    if missing := [t for t in tokenizer.tokens[:tokenizer.n_music_tokens] if t not in old_rows]:
        raise RuntimeError(f"The pretrained model doesn't know {len(missing)} music tokens. Pretrain again with this code.")

    embedding = model.embedding.weight.detach().clone()
    for i, token in enumerate(tokenizer.tokens):
        if token in old_rows:
            embedding[i] = state["embedding.weight"][old_rows[token]]
    state["embedding.weight"] = embedding
    model.load_state_dict(state)
    return model
