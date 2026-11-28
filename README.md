# Financial Sentiment Analysis — Built From Scratch

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Params](https://img.shields.io/badge/parameters-12.6M-blueviolet)
![Macro--F1](https://img.shields.io/badge/val%20macro--F1-0.729-success)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

> **A BERT-style Transformer, written line by line in PyTorch, that reads financial text and decides whether it is good news, bad news, or no news.**
> No pretrained weights. No cluster. One GPU and 2,264 sentences.

---

## From the desk of the builder

Every financial sentiment model you meet today is a 100M+ parameter model fine-tuned on a mountain of text and a budget most of us will never see.

I had neither. What I had was 2,264 labelled sentences, a single GPU, and a question worth answering: **can you build the machine itself — not rent it — and still get a result that means something?**

So I did. Every embedding, every attention head, every residual connection, every gradient step — written by hand, no `from_pretrained` shortcut for the model. It reached a **0.729 validation macro-F1** on financial text it had never seen.

This repository is that work, documented end to end: the data decisions, the architecture, the training loop, and the honest limits. It is a proof of capability, not a product — yet.

---

## Why this matters

Financial text is where money changes hands on the strength of a sentence.

- An earnings release that says *"operating profit rose to EUR 13.1 mn"* is not the same signal as *"the company has no plans to..."* — and at scale, no human team reads all of it.
- Sentiment is the cheapest, fastest feature you can extract from filings, newswires, and call transcripts. It feeds risk flags, event studies, and screening pipelines.
- Most available tools are black boxes behind an API. This one is **12.6M parameters you can read, run, and retrain on a laptop-class GPU.**

The point was never to beat a billion-parameter model. The point was to understand the machine well enough to know exactly why it succeeds and exactly where it fails.

---

## Headline results

| Metric | Value |
|---|---|
| **Best validation macro-F1** | **0.729** (epoch 12) |
| Majority-class baseline (macro-F1) | ~0.25 |
| Improvement over baseline | **~2.9×** |
| Model parameters | 12.6M |
| Training sentences | 967 (after rebalancing) |
| Hardware | single CUDA GPU |
| Pretrained weights used | **none** (tokenizer only) |

**Validation macro-F1, epoch by epoch** — published as-is, not cherry-picked:

