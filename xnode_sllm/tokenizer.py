from dataclasses import dataclass
from typing import List, Dict, Tuple
import json
import os


SPECIAL_TOKENS = {
    "<pad>": 0,
    "<unk>": 1,
    "<bos>": 2,
    "<eos>": 3,
    "<sep>": 4,  # separates user input and agent response
}


@dataclass
class TokenizerConfig:
    lower: bool = True


class SimpleWhitespaceTokenizer:
    def __init__(self, vocab: Dict[str, int] | None = None, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()
        self.stoi: Dict[str, int] = dict(SPECIAL_TOKENS) if vocab is None else vocab
        self.itos: Dict[int, str] = {i: s for s, i in self.stoi.items()}

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS["<pad>"]

    @property
    def bos_id(self) -> int:
        return SPECIAL_TOKENS["<bos>"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS["<eos>"]

    @property
    def sep_id(self) -> int:
        return SPECIAL_TOKENS["<sep>"]

    def fit(self, texts: List[str], min_freq: int = 1, max_vocab: int | None = 20000) -> None:
        from collections import Counter

        counter: Counter[str] = Counter()
        for text in texts:
            if self.config.lower:
                text = text.lower()
            counter.update(text.strip().split())
        # reserve special tokens
        vocab_items = [(tok, cnt) for tok, cnt in counter.items() if cnt >= min_freq]
        vocab_items.sort(key=lambda x: (-x[1], x[0]))
        if max_vocab is not None:
            vocab_items = vocab_items[: max(0, max_vocab - len(SPECIAL_TOKENS))]
        self.stoi = dict(SPECIAL_TOKENS)
        for tok, _ in vocab_items:
            if tok not in self.stoi:
                self.stoi[tok] = len(self.stoi)
        self.itos = {i: s for s, i in self.stoi.items()}

    def encode(self, text: str) -> List[int]:
        if self.config.lower:
            text = text.lower()
        tokens = text.strip().split()
        return [self.stoi.get(tok, SPECIAL_TOKENS["<unk>"]) for tok in tokens]

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if i in (self.pad_id, self.bos_id, self.eos_id, self.sep_id):
                continue
            toks.append(self.itos.get(i, "<unk>"))
        return " ".join(toks)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi, "config": self.config.__dict__}, f)

    @classmethod
    def load(cls, path: str) -> "SimpleWhitespaceTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab=data["stoi"], config=TokenizerConfig(**data["config"]))
        return tok

