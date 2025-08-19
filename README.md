## XNode Small Language Model (SLLM) for Agent Routing and Communication

This project provides a minimal end-to-end training pipeline for a small language model that:
- Classifies human intent
- Generates short agent responses

It uses a compact decoder-only Transformer trained with a multitask objective:
- Intent classification from the input segment
- Causal language modeling of the response segment conditioned on the input

### Quickstart

1) Create a Python environment and install dependencies:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

2) Generate a small synthetic dataset and train:
```bash
python -m xnode_sllm.scripts.generate_synthetic_data --out data/intents_synthetic.json --num_examples 2000
python -m xnode_sllm.train --data data/intents_synthetic.json --epochs 3 --batch_size 64
```

3) Run a quick eval and sample generations:
```bash
python -m xnode_sllm.train --data data/intents_synthetic.json --epochs 0 --eval_only --load_dir artifacts/latest
```

Artifacts (tokenizer + model weights + config) are saved under `artifacts/`.

### Project Structure

```
xnode_sllm/
  __init__.py
  config.py
  tokenizer.py
  datasets.py
  model.py
  train.py
  scripts/
    generate_synthetic_data.py
data/
  intents_synthetic.json            # created by the script
artifacts/
  latest/                           # saved after training
```

### Notes
- The tokenizer is a simple whitespace tokenizer with a small vocabulary and special tokens.
- The model is intentionally small for demonstration and fast iteration. Increase `d_model`, `n_layers`, and dataset size for better accuracy.
- For real datasets (e.g., SNIPS or RASA), convert to the JSON format produced by `generate_synthetic_data.py`.

