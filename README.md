# tiny-gpt

A small GPT written from scratch: tokenizer, transformer, training loop and a streaming API.
It writes short children's stories. It is built on PyTorch, with no model library, so every
step can be read.

![How it is built and used](docs/architecture.svg)

To watch it write a story one piece at a time, open
[`docs/explainer.html`](docs/explainer.html) in a browser. It shows the real attention and the
real choices of the trained model.

## Results

| | |
|---|---|
| Parameters | 12.2 million |
| Training | 8,000 steps, 131 million tokens; about 45 minutes of running time on an M5 Pro, not counting one long pause |
| Test loss | **1.55** (perplexity 4.7). A model that only sees the previous token: 3.63 |
| Copied text | 0.5% of 20-token runs appear in the training data. For 1,000 real unseen stories: 1.5% |
| Speed on 2 CPU threads | about 1,000 tokens a second |

20,758 stories were held out of training. Half of them picked the best checkpoint, and the
other 10,379 gave the score above, so nothing was tuned against it.

Samples are in [`reports/samples.md`](reports/samples.md): the first story for each prompt,
not hand-picked. The grammar is good and the stories hold together for a few sentences, then
characters swap names and the plot wanders. That is what 12 million parameters can do.

## Use it

```bash
make setup
make data        # tokenizer and encoded stories, about 30 seconds
make train       # stop it any time; running it again continues
make evaluate
make serve       # API on http://127.0.0.1:8762
```

```bash
curl -N 127.0.0.1:8762/stories -H 'content-type: application/json' \
  -d '{"prompt": "The dragon was sad because", "max_tokens": 200, "seed": 1}'
```

The story arrives as server-sent events, one `data:` line per piece of text, then
`data: [DONE]`. The same seed gives the same story.

## How it works

1. **Tokenizer** ([`tokenizer.py`](src/tiny_gpt/tokenizer.py)). Byte-pair encoding: start
   with the 256 possible bytes, then keep joining the most common pair until there are 4,096
   tokens. Any text can be encoded, even emoji.
2. **Model** ([`model.py`](src/tiny_gpt/model.py)). 6 layers, 6 attention heads, 384 numbers
   per token, and a context of 512 tokens. It uses the parts found in current large models:
   rotary positions, RMSNorm, SwiGLU, and an input table that doubles as the output layer.
3. **Training** ([`train.py`](src/tiny_gpt/train.py)). AdamW with warmup and a cosine decay,
   bfloat16 on the GPU, and gradient clipping. Each step's batch depends only on the step
   number, so a resumed run sees exactly the data it would have seen anyway.
4. **Generation** ([`generate.py`](src/tiny_gpt/generate.py)). A key-value cache means each
   new token costs one small step, not a pass over the whole story. Then temperature and top-p
   pick the next token.

The tests check what matters most: the model cannot see future tokens, generation with the
cache matches generation without it, any text survives a round trip through the tokenizer, and
a small model can learn a batch by heart.

## Safety and serving

- **Safe loading.** Weights ship as safetensors, which hold numbers only. A pickle file can run
  code when it loads. Checksums are checked at startup.
- **Local by default.** The API has no login, so it listens only on this machine. Put it behind
  authentication before exposing it.
- **Bounded work.** At most 4 stories are written at once (`MAX_ACTIVE`). Anyone else gets a
  503 with `Retry-After`. A reader who disconnects frees their slot straight away; a test
  checks this with Python's garbage collector turned off.
- **Crash-safe training.** Checkpoints are written to a temporary file and then renamed, so a
  crash cannot leave half a file.
- **Container.** Non-root, read-only filesystem, no Linux capabilities, CPU-only PyTorch, with
  the model mounted.
- **Monitoring.** `/metrics` has requests by outcome, tokens written, and time per story. Logs
  are JSON, and they record sizes and timings, never the prompt.

## Limits

- It knows only TinyStories: simple words and simple plots. Ask about anything else and it
  will still tell a story.
- It was trained on a quarter of the dataset. More data and a larger model would help most.

## Licence and credits

Created, owned and maintained by [Tarun Patnala](https://github.com/tarunpatnala). The code is
under the [MIT licence](LICENSE).

Data: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Eldan and Li
([paper](https://arxiv.org/abs/2305.07759)), under
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Its stories were written by GPT-3.5 and GPT-4.
The dataset is downloaded by `make data` and is not included here.

Ideas used: [byte-pair encoding](https://arxiv.org/abs/1508.07909) (Sennrich et al.),
[rotary positions](https://arxiv.org/abs/2104.09864) (Su et al.),
[RMSNorm](https://arxiv.org/abs/1910.07467) (Zhang and Sennrich) and
[SwiGLU](https://arxiv.org/abs/2002.05202) (Shazeer).

## Layout

```
config.toml              every setting for a run
src/tiny_gpt/
  tokenizer.py           byte-pair encoding
  data.py                download, clean, tokenize to flat files
  model.py               the transformer
  train.py               training loop with resume
  generate.py            sampling and the key-value cache
  export.py              weights and checksums for serving
  evaluate.py            test loss, copy check, speed
  serve.py               streaming HTTP API
docs/                    diagram, explainer, and the script that records its numbers
reports/                 results and samples from the last run
```
