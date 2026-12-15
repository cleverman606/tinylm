"""Score a checkpoint on the simple-facts test sets (greedy decoding).

An answer counts as correct if it contains the key word (e.g. "blue") and, for
yes/no questions, starts with the right Yes/No.
Usage: python eval_qa.py [--ckpt out/qa_model.pt] [--show 5]
"""
import argparse
import os
import re
from collections import defaultdict

import torch
from tokenizers import Tokenizer

from model import Config, TinyLM
from qa_data import test_sets

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = TinyLM(Config(**ck["config"])).eval()
    m.load_state_dict(ck["model"])
    return m


def answer(model, tok, prompt, max_new=24):
    ids = torch.tensor([tok.encode(prompt).ids])
    out = model.generate(ids, max_new, temperature=1.0, top_k=1,
                         stop_id=tok.token_to_id("<|endoftext|>"))[0, ids.shape[1]:].tolist()
    text = tok.decode([t for t in out if t != tok.token_to_id("<|endoftext|>")])
    text = text.split("\n")[0]
    if not prompt.startswith("Q:"):          # story format: answer ends at the closing quote
        text = text.split('"')[0]
    # The model learned to stop only weakly, and every taught answer is one sentence: keep the first.
    m = re.search(r"[.!?]", text)
    return (text[:m.end()] if m else text).strip()


def correct(ans, key):
    a = ans.lower()
    if key in ("yes", "no"):
        return a.startswith(key)
    return key.lower() in a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "out", "qa_model.pt"))
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    model, tok = load(args.ckpt), Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))
    for name, items in test_sets().items():
        res = defaultdict(lambda: [0, 0])
        shown = 0
        for prompt, _completion, key, _cat in items:
            a = answer(model, tok, prompt)
            ok = correct(a, key)
            fmt = "plain" if prompt.startswith("Q:") else "story"
            res[fmt][0] += ok
            res[fmt][1] += 1
            if shown < args.show and fmt == "plain":
                print(f"   {'OK ' if ok else 'BAD'} {prompt.splitlines()[0][3:]}  ->  {a}")
                shown += 1
        tot = [sum(r[0] for r in res.values()), sum(r[1] for r in res.values())]
        parts = "  ".join(f"{k} {v[0]}/{v[1]} ({v[0] / v[1]:.0%})" for k, v in sorted(res.items()))
        print(f"{name:18s} total {tot[0]}/{tot[1]} ({tot[0] / tot[1]:.0%})   {parts}")


if __name__ == "__main__":
    main()
