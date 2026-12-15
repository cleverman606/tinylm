# tinylm: a 7.2M-parameter story model trained from scratch

A small Llama-style language model trained from scratch on a 4-core CPU (no GPU)
for 2.7 hours, on the TinyStories dataset (simple English children's stories).

## Results

| | |
|---|---|
| Parameters | 7.16M (dim 288, 6 layers, 6 heads, SwiGLU 768, vocab 4,096, context 256) |
| Training | 16,820 steps x 8,192 tokens = 138M tokens, 2.68 h on 4 CPU cores (bf16 + torch.compile) |
| Held-out loss | 1.477 on 2M unseen tokens (perplexity 4.38, 0.54 bits per character) |

Validation loss during training: 2.56 (step 500), 1.95 (2k), 1.70 (6k), 1.58 (10k), 1.50 (14k), 1.47 (16.8k).

Sample (prompt: "Lily wanted a puppy, but her mom said"):

> Lily wanted a puppy, but her mom said no. She said it was too loud and messy and looked like a dog.
> Lily was sad and angry. She cried and cried. Then, her mom took her to the park. There, she saw a boy
> sitting on a bench...

It writes grammatical, simple stories with names, dialogue and endings, but loses track of who is who
and is not a general-purpose assistant: it only knows the world of TinyStories.

## Files

| File | What it does |
|---|---|
| `model.py` | The transformer: RMSNorm, rotary embeddings, SwiGLU, grouped-query attention, KV cache |
| `prepare.py` | Trains the BPE tokenizer and tokenizes the data into `data/*.bin` |
| `train.py` | Training loop: AdamW, warmup + cosine schedule, bf16, eval, checkpoint/resume |
| `evaluate.py` | Held-out loss and perplexity |
| `sample.py` | Generates text from a prompt |
| `tokenizer.json` | The trained tokenizer |
| `out/model.pt` | Trained weights (use this one); `out/ckpt.pt` also has optimizer state for resuming |
| `train_log.txt` | Full training log |

## Running it

```bash
pip install torch numpy tokenizers
python sample.py "Once upon a time" --n 3
```

## Training a bigger one on an RTX 5070

The same code uses CUDA automatically. Download the data again (`data/` is not needed for sampling):
TinyStoriesV2-GPT4-train.txt and TinyStoriesV2-GPT4-valid.txt from huggingface.co/datasets/roneneldan/TinyStories,
saved as `data/train_part.txt` and `data/valid.txt`, then:

```bash
python prepare.py
python train.py --hours 3 --dim 512 --layers 8 --heads 8 --hidden 1376 --batch 64
```

That is about a 30M-parameter model; a 5070 should process far more tokens per second than this CPU did.
On Windows, add `--no_compile` if torch.compile is not available.

## Fine-tuned to answer simple questions

`finetune.py` teaches the story model to answer child-level questions, using 194 facts
from `qa_data.py` (colors, animal sounds, homes, food, baby animals, opposites, legs, tools...).
Each batch is half Q&A (loss on the answers only) and half stories, so it keeps its story writing.
13 minutes on CPU, saved as `out/qa_model.pt`.

```bash
python ask.py "What is a baby cat called?"      # -> A baby cat is called a kitten.
python ask.py                                   # type questions interactively
```

Scored with `eval_qa.py` (first sentence of a greedy answer must contain the right word):

| Test | Before | After |
|---|---|---|
| Taught facts, asked with wordings and names never trained on | 4% | 33% |
| Facts never taught (e.g. "What color is snow?") | 8% | 16% |
| Story writing, held-out loss (lower is better) | 1.477 | 1.495 |

A longer, Q&A-heavier run (`--steps 3000 --qa_batch 24 --story_batch 8`, not included) scored worse (31% / 11%) and lost more story skill.
Limits: it is often wrong even on taught facts, it barely knows anything it was not taught, it
says nothing sensible outside the world of children's stories, and on its own it rarely stops
after one sentence, so `ask.py` shows the first sentence only.

## License

The code, the tokenizer, the Q&A facts in `qa_data.py` and the trained weights in `out/` are released
under the [MIT License](LICENSE).

The models were trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan & Li, 2023), which is licensed under CDLA-Sharing-1.0. The dataset itself is not included in
this repository; if you download and redistribute it, follow its license.
