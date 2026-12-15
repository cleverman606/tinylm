"""Generate text from a trained checkpoint.

Usage: python sample.py "Once upon a time" [--n 3] [--temp 0.8]
"""
import argparse
import os

import torch
from tokenizers import Tokenizer

from model import Config, TinyLM

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?", default="Once upon a time")
ap.add_argument("--n", type=int, default=3)
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--top_k", type=int, default=40)
ap.add_argument("--max_new", type=int, default=240)
ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "model.pt"))
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
ck = torch.load(args.ckpt, map_location="cpu")
model = TinyLM(Config(**ck["config"]))
model.load_state_dict(ck["model"])
tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))
eot = tok.token_to_id("<|endoftext|>")

for i in range(args.n):
    ids = torch.tensor([tok.encode(args.prompt).ids])
    out = model.generate(ids, args.max_new, args.temp, args.top_k, stop_id=eot)[0].tolist()
    text = tok.decode([t for t in out if t != eot])
    print(f"--- sample {i + 1} ---\n{text}\n")
