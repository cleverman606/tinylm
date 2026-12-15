"""Train a byte-level BPE tokenizer and tokenize TinyStories into uint16 arrays.

Usage: python prepare.py [--vocab 4096]
Reads data/train_part.txt and data/valid.txt, writes tokenizer.json,
data/train.bin and data/val.bin.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def stories(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    parts = [s.strip() for s in text.split(EOT)]
    return [s for s in parts if len(s) > 20]   # drops the truncated tail of a partial download too


def train_tokenizer(texts, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


_tok = None


def _init(path):
    global _tok
    _tok = Tokenizer.from_file(path)


def _encode(batch):
    eot = _tok.token_to_id(EOT)
    out = []
    for enc in _tok.encode_batch(batch):
        out.extend(enc.ids)
        out.append(eot)
    return np.array(out, dtype=np.uint16)


def encode_all(texts, tok_path, procs=4):
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    with Pool(procs, initializer=_init, initargs=(tok_path,)) as p:
        return np.concatenate(p.map(_encode, chunks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()

    train = stories(os.path.join(DATA, "train_part.txt"))
    val = stories(os.path.join(DATA, "valid.txt"))
    print(f"stories: train {len(train):,}  val {len(val):,}")

    tok_path = os.path.join(HERE, "tokenizer.json")
    tok = train_tokenizer(train[:200_000], args.vocab)
    tok.save(tok_path)
    print("tokenizer saved, vocab", tok.get_vocab_size())

    for name, texts in (("train", train), ("val", val)):
        ids = encode_all(texts, tok_path)
        ids.tofile(os.path.join(DATA, f"{name}.bin"))
        chars = sum(len(t) for t in texts)
        print(f"{name}: {len(ids):,} tokens ({chars / len(ids):.2f} chars/token)")
