"""Fine-tune the story model to answer simple questions.

Each batch mixes packed Q&A examples (loss only on the answers) with ordinary
TinyStories text, so the model learns to answer without forgetting how to write.
Usage: python finetune.py [--steps 1500]
Writes out/qa_model.pt.
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Config, TinyLM
from qa_data import sample_train, split_facts

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--qa_batch", type=int, default=16)
ap.add_argument("--story_batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--base", default=os.path.join(HERE, "out", "model.pt"))
ap.add_argument("--out", default=os.path.join(HERE, "out", "qa_model.pt"))
ap.add_argument("--no_compile", action="store_true")
args = ap.parse_args()

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(args.base, map_location=device)
cfg = Config(**ck["config"])
model = TinyLM(cfg).to(device)
model.load_state_dict(ck["model"])
T = cfg.max_seq_len
tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))
EOT = tok.token_to_id("<|endoftext|>")
stories = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
train_idx, _ = split_facts()
rng = random.Random(0)


def qa_sequence():
    """Pack random Q&A examples into T+1 tokens; targets are -100 except on answers."""
    ids, learn = [EOT], [False]
    while len(ids) < T + 1:
        p, c = sample_train(rng, train_idx)
        pi, ci = tok.encode(p).ids, tok.encode(c).ids + [EOT]
        ids += pi + ci
        learn += [False] * len(pi) + [True] * len(ci)
    ids, learn = ids[:T + 1], learn[:T + 1]
    x = torch.tensor(ids[:-1])
    y = torch.tensor([t if l else -100 for t, l in zip(ids[1:], learn[1:])])
    return x, y


def get_batch():
    xs, ys = zip(*(qa_sequence() for _ in range(args.qa_batch)))
    ix = np.random.randint(0, len(stories) - T - 1, args.story_batch)
    sx = torch.from_numpy(np.stack([stories[i:i + T] for i in ix]).astype(np.int64))
    sy = torch.from_numpy(np.stack([stories[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
    return torch.cat([torch.stack(xs), sx]).to(device), torch.cat([torch.stack(ys), sy]).to(device)


opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
fwd = model if args.no_compile else torch.compile(model)


def lr_at(s):
    if s < args.warmup:
        return args.lr * (s + 1) / args.warmup
    p = (s - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * p)))


t0 = time.time()
model.train()
for step in range(1, args.steps + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch()
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        _, loss = fwd(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 100 == 0:
        print(f"step {step}/{args.steps} loss {loss.item():.3f} elapsed {(time.time() - t0) / 60:.1f}m", flush=True)

torch.save({"model": model.state_dict(), "config": cfg.__dict__, "base": args.base,
            "finetune_steps": args.steps}, args.out)
print(f"DONE saved {args.out} in {(time.time() - t0) / 60:.1f}m", flush=True)
