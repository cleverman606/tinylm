"""Train TinyLM on the tokenized TinyStories data (CPU or GPU).

Usage: python train.py [--hours 3] [--resume]
Writes checkpoints to out/ckpt.pt and logs to out/log.txt.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import Config, TinyLM

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=3.0, help="wall-clock training budget")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--min_lr", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--max_steps", type=int, default=0, help="0 = estimate from --hours after timing")
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--no_compile", action="store_true")
ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast")
ap.add_argument("--dim", type=int, default=288)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--kv_heads", type=int, default=6)
ap.add_argument("--hidden", type=int, default=768)
ap.add_argument("--out", default=os.path.join(HERE, "out"))
args = ap.parse_args()

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out, exist_ok=True)
log_f = open(os.path.join(args.out, "log.txt"), "a")


def log(msg):
    print(msg, flush=True)
    log_f.write(msg + "\n")
    log_f.flush()


train_data = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")
vocab = json.load(open(os.path.join(HERE, "tokenizer.json")))["model"]["vocab"]


def batch(data, bs):
    ix = np.random.randint(0, len(data) - args.seq - 1, bs)
    x = torch.from_numpy(np.stack([data[i:i + args.seq] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + args.seq] for i in ix]).astype(np.int64))
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, iters=40):
    model.eval()
    rng_state = np.random.get_state()
    np.random.seed(0)                       # same val batches every time
    with amp():
        losses = [fwd(*batch(val_data, args.batch))[1].item() for _ in range(iters)]
    np.random.set_state(rng_state)
    model.train()
    return sum(losses) / len(losses)


ckpt_path = os.path.join(args.out, "ckpt.pt")
step, best_val, max_steps = 0, float("inf"), args.max_steps
if args.resume and os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = Config(**ck["config"])
    model = TinyLM(cfg).to(device)
    model.load_state_dict(ck["model"])
    step, best_val, max_steps = ck["step"], ck["best_val"], ck["max_steps"]
else:
    cfg = Config(vocab_size=len(vocab), dim=args.dim, n_layers=args.layers, n_heads=args.heads,
                 n_kv_heads=args.kv_heads, hidden_dim=args.hidden, max_seq_len=args.seq)
    model = TinyLM(cfg).to(device)

decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=(device == "cuda"))
if args.resume and os.path.exists(ckpt_path):
    opt.load_state_dict(ck["optim"])

log(f"device={device} threads={torch.get_num_threads()} params={model.num_params() / 1e6:.2f}M "
    f"train_tokens={len(train_data) / 1e6:.1f}M config={cfg.__dict__}")


fwd = model if args.no_compile else torch.compile(model)


def amp():
    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=not args.fp32)


def lr_at(s):
    if s < args.warmup:
        return args.lr * (s + 1) / args.warmup
    p = min(1.0, (s - args.warmup) / max(1, max_steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * p))


def save():
    torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "config": cfg.__dict__,
                "step": step, "best_val": best_val, "max_steps": max_steps}, ckpt_path + ".tmp")
    os.replace(ckpt_path + ".tmp", ckpt_path)


tokens_per_step = args.batch * args.seq
t0 = time.time()
t_last = t0
model.train()
while True:
    if max_steps and step >= max_steps:
        break
    if not max_steps and step == 20:
        t20 = time.time()
    if not max_steps and step == 60:        # time steps 20-60 (after compile), fix schedule to the budget
        sec = (time.time() - t20) / 40
        max_steps = int(args.hours * 3600 / sec)
        log(f"{sec:.2f}s/step, {tokens_per_step / sec:,.0f} tok/s -> max_steps={max_steps} "
            f"(~{max_steps * tokens_per_step / 1e6:.0f}M tokens)")
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = batch(train_data, args.batch)
    with amp():
        _, loss = fwd(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1

    if step % 50 == 0:
        now = time.time()
        log(f"step {step}/{max_steps} loss {loss.item():.3f} lr {lr_at(step):.2e} "
            f"{50 * tokens_per_step / (now - t_last):,.0f} tok/s elapsed {(now - t0) / 60:.1f}m")
        t_last = now
    if step % args.eval_every == 0 or step == max_steps:
        v = evaluate(model)
        best_val = min(best_val, v)
        log(f"EVAL step {step} val_loss {v:.4f} ppl {math.exp(v):.2f}")
        save()

log(f"DONE step {step} best_val {best_val:.4f} time {(time.time() - t0) / 3600:.2f}h")
