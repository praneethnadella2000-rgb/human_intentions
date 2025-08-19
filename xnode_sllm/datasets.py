from dataclasses import dataclass
from typing import List, Dict, Tuple
import json
import torch
from torch.utils.data import Dataset


@dataclass
class IntentExample:
    text: str           # user input
    intent: str         # label string
    response: str       # agent response text


class IntentDataset(Dataset):
    def __init__(self, path: str, tokenizer, label_to_id: Dict[str, int], max_seq_len: int = 128):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.examples: List[IntentExample] = [IntentExample(**x) for x in raw]
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        input_ids = [self.tokenizer.bos_id] + self.tokenizer.encode(ex.text) + [self.tokenizer.sep_id]
        response_ids = self.tokenizer.encode(ex.response) + [self.tokenizer.eos_id]
        full = input_ids + response_ids
        if len(full) > self.max_seq_len:
            full = full[: self.max_seq_len]

        # Build labels: -100 for input segment (ignored by LM loss), token ids for response
        ignore_index = -100
        labels = [ignore_index] * len(input_ids) + response_ids
        labels = labels[: len(full)]

        # Pad
        pad_len = self.max_seq_len - len(full)
        if pad_len > 0:
            full = full + [self.tokenizer.pad_id] * pad_len
            labels = labels + [ignore_index] * pad_len

        intent_id = self.label_to_id[ex.intent]
        return {
            "input_ids": torch.tensor(full, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "intent": torch.tensor(intent_id, dtype=torch.long),
        }


def build_label_maps(examples: List[IntentExample]) -> Dict[str, int]:
    intents = sorted({ex.intent for ex in examples})
    return {name: i for i, name in enumerate(intents)}

