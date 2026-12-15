"""Ask the fine-tuned model a simple question.

Usage: python ask.py "What color is the sky?"      (one question)
       python ask.py                               (type questions, empty line to quit)
"""
import os
import sys

from tokenizers import Tokenizer

from eval_qa import answer, load

HERE = os.path.dirname(os.path.abspath(__file__))
model = load(os.path.join(HERE, "out", "qa_model.pt"))
tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))


def ask(q):
    return answer(model, tok, f"Q: {q.strip()}\nA:")


if len(sys.argv) > 1:
    for q in sys.argv[1:]:
        print(f"Q: {q}\nA: {ask(q)}\n")
else:
    while (q := input("Q: ").strip()):
        print(f"A: {ask(q)}\n")
