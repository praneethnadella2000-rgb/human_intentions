import os
import json
from typing import Dict
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from .tokenizer import SimpleWhitespaceTokenizer
from .config import load_config, ModelConfig
from .model import IntentLM


class InferenceRequest(BaseModel):
    text: str
    max_new_tokens: int = 32


class InferenceResponse(BaseModel):
    intent: str
    intent_scores: Dict[str, float]
    response: str


def load_artifacts(load_dir: str):
    tok = SimpleWhitespaceTokenizer.load(os.path.join(load_dir, "tokenizer.json"))
    mcfg = load_config(os.path.join(load_dir, "model_config.json"), ModelConfig)
    with open(os.path.join(load_dir, "label_map.json"), "r", encoding="utf-8") as f:
        label_maps = json.load(f)
    id_to_label = {int(k): v for k, v in label_maps["id_to_label"].items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    state = torch.load(os.path.join(load_dir, "model.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return tok, model, id_to_label, device


def greedy_generate(model: IntentLM, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(input_ids)
            logits = out["logits"][:, -1, :]
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_id], dim=1)
    return input_ids


def build_app(load_dir: str = "artifacts/latest") -> FastAPI:
    tokenizer, model, id_to_label, device = load_artifacts(load_dir)
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/infer", response_model=InferenceResponse)
    def infer(req: InferenceRequest):
        # Build input sequence: <bos> text <sep>
        ids = [tokenizer.bos_id] + tokenizer.encode(req.text) + [tokenizer.sep_id]
        input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            out = model(input_ids)
            cls = out["cls_logits"].softmax(dim=-1).squeeze(0)
            intent_id = int(torch.argmax(cls).item())
            intent_scores = {id_to_label[i]: float(cls[i].item()) for i in range(len(id_to_label))}
        # Generate
        gen_ids = greedy_generate(model, input_ids, req.max_new_tokens)
        gen = gen_ids[0].tolist()
        # Take tokens after the first <sep>
        try:
            sep_idx = gen.index(tokenizer.sep_id)
        except ValueError:
            sep_idx = len(gen) - 1
        resp_ids = gen[sep_idx + 1 :]
        response_text = tokenizer.decode(resp_ids)
        return InferenceResponse(intent=id_to_label[intent_id], intent_scores=intent_scores, response=response_text)

    return app


app = build_app(os.environ.get("SLLM_LOAD_DIR", "artifacts/latest"))

