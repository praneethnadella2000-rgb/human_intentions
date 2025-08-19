from dataclasses import dataclass, asdict
from typing import Optional
import json
import os


@dataclass
class ModelConfig:
    vocab_size: int
    max_seq_len: int = 128
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 768
    dropout: float = 0.1
    num_intents: int = 12


@dataclass
class TrainConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    epochs: int = 5
    batch_size: int = 64
    grad_clip_norm: float = 1.0
    eval_every_steps: int = 200
    seed: int = 42
    device: Optional[str] = None  # auto


def save_config(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(obj), f, indent=2)


def load_config(path: str, cls):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return cls(**data)

