"""Measure loss/perplexity on held-out TinyStories text (non-overlapping 256-token windows).

Usage: python evaluate.py [--tokens 2000000]
"""
import argparse, math, os
import numpy as np, torch
from model import Config, TinyLM

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=2_000_000)
ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "model.pt"))
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location="cpu")
cfg = Config(**ck["config"]); model = TinyLM(cfg).eval(); model.load_state_dict(ck["model"])
data = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")
T = cfg.max_seq_len
n = min(args.tokens, len(data) - 1) // T
tot, cnt = 0.0, 0
with torch.no_grad():
    for i in range(0, n, 32):
        idx = np.arange(i, min(i + 32, n)) * T
        x = torch.from_numpy(np.stack([data[j:j + T] for j in idx]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[j + 1:j + T + 1] for j in idx]).astype(np.int64))
        _, loss = model(x, y)
        tot += loss.item() * y.numel(); cnt += y.numel()
l = tot / cnt
chars_per_tok = 3.96
print(f"held-out tokens {cnt:,}  loss {l:.4f}  perplexity {math.exp(l):.2f}  "
      f"bits/char {l / math.log(2) / chars_per_tok:.3f}")
