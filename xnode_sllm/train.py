import argparse
import json
import math
import os
import random
from dataclasses import asdict
from typing import Dict, List

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from .tokenizer import SimpleWhitespaceTokenizer
from .datasets import IntentDataset, IntentExample
from .config import ModelConfig, TrainConfig, save_config
from .model import IntentLM


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_examples(path: str) -> List[IntentExample]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [IntentExample(**x) for x in raw]


def build_tokenizer(train_examples: List[IntentExample]):
    texts = [ex.text for ex in train_examples] + [ex.response for ex in train_examples]
    tok = SimpleWhitespaceTokenizer()
    tok.fit(texts, min_freq=1, max_vocab=20000)
    return tok


def collate_fn(batch, pad_id: int):
    keys = batch[0].keys()
    collated = {}
    for k in keys:
        if k in ("input_ids", "labels"):
            collated[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            collated[k] = torch.tensor([b[k] for b in batch])
    return collated


def evaluate(model: IntentLM, data_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            intents = batch["intent"].to(device)
            out = model(input_ids=input_ids)
            preds = out["cls_logits"].argmax(dim=-1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(intents.detach().cpu().tolist())
    acc = accuracy_score(all_labels, all_preds)
    return {"intent_acc": float(acc)}


def save_artifacts(save_dir: str, tok: SimpleWhitespaceTokenizer, model: IntentLM, mcfg: ModelConfig, tcfg: TrainConfig, label_to_id: Dict[str, int]):
    os.makedirs(save_dir, exist_ok=True)
    tok.save(os.path.join(save_dir, "tokenizer.json"))
    torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    save_config(mcfg, os.path.join(save_dir, "model_config.json"))
    save_config(tcfg, os.path.join(save_dir, "train_config.json"))
    with open(os.path.join(save_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": {str(v): k for k, v in label_to_id.items()}}, f, indent=2)


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    examples = load_examples(args.data)
    # Split train/val
    train_ex, val_ex = train_test_split(examples, test_size=0.1, random_state=args.seed, stratify=[e.intent for e in examples])

    tokenizer = build_tokenizer(train_ex)
    # Build label map
    intent_names = sorted({e.intent for e in examples})
    label_to_id = {name: i for i, name in enumerate(intent_names)}

    # Model config
    mcfg = ModelConfig(
        vocab_size=len(tokenizer.stoi),
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        num_intents=len(label_to_id),
    )
    tcfg = TrainConfig(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_clip_norm=args.grad_clip_norm,
        eval_every_steps=args.eval_every_steps,
        seed=args.seed,
        device=str(device),
    )

    # Datasets and loaders
    train_ds = IntentDataset(args.data, tokenizer, label_to_id, max_seq_len=mcfg.max_seq_len)
    val_ds = IntentDataset(args.data, tokenizer, label_to_id, max_seq_len=mcfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=True, collate_fn=lambda b: collate_fn(b, tokenizer.pad_id))
    val_loader = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False, drop_last=False, collate_fn=lambda b: collate_fn(b, tokenizer.pad_id))

    model = IntentLM(
        vocab_size=mcfg.vocab_size,
        num_intents=mcfg.num_intents,
        max_seq_len=mcfg.max_seq_len,
        d_model=mcfg.d_model,
        n_layers=mcfg.n_layers,
        n_heads=mcfg.n_heads,
        d_ff=mcfg.d_ff,
        dropout=mcfg.dropout,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=tcfg.learning_rate, weight_decay=tcfg.weight_decay)

    def lr_lambda(step):
        if step < tcfg.warmup_steps:
            return float(step) / float(max(1, tcfg.warmup_steps))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.eval_only:
        model.load_state_dict(torch.load(os.path.join(args.load_dir, "model.pt"), map_location=device))
        tokenizer = SimpleWhitespaceTokenizer.load(os.path.join(args.load_dir, "tokenizer.json"))
        print(evaluate(model, val_loader, device))
        return

    global_step = 0
    best_acc = 0.0
    for epoch in range(tcfg.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{tcfg.epochs}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            intents = batch["intent"].to(device)
            out = model(input_ids=input_ids, labels=labels, intents=intents)
            loss = out["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            global_step += 1

            if global_step % 25 == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lm": f"{(out['loss_lm'].item() if out['loss_lm'] is not None else 0.0):.4f}",
                    "intent": f"{(out['loss_intent'].item() if out['loss_intent'] is not None else 0.0):.4f}",
                })

            if global_step % tcfg.eval_every_steps == 0:
                metrics = evaluate(model, val_loader, device)
                pbar.set_postfix({"val_intent_acc": f"{metrics['intent_acc']:.3f}"})
                if metrics["intent_acc"] > best_acc:
                    best_acc = metrics["intent_acc"]
                    save_dir = os.path.join(args.save_dir, "best")
                    save_artifacts(save_dir, tokenizer, model, mcfg, tcfg, label_to_id)

        # end epoch
    # final save
    latest_dir = os.path.join(args.save_dir, "latest")
    save_artifacts(latest_dir, tokenizer, model, mcfg, tcfg, label_to_id)
    print({"best_val_intent_acc": best_acc})


def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--save_dir", type=str, default="artifacts")
    p.add_argument("--load_dir", type=str, default="artifacts/latest")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--eval_every_steps", type=int, default=200)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--d_model", type=int, default=192)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--d_ff", type=int, default=768)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    os.makedirs("data", exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    train(args)

