# Mindful LLM

Building a GPT-style large language model step by step, from first principles, in plain PyTorch. A learning log by Santosh Roy.

**Read the lessons online:** https://massivebot2020.github.io/mindful-llm/

Each lesson is a self-contained folder with notes, a runnable script, worked examples with real numbers (`examples.py`), and the actual output of every script.

## Lessons

| # | Lesson | Key idea | Runs on |
|---|---|---|---|
| 01 | [Bigram model](01-bigram/) | Language model = P(next \| context); counting vs. gradient descent | CPU, seconds |
| 02 | Self-attention | Letting tokens look at earlier tokens | CPU |
| 03 | The transformer block | Multi-head attention, MLP, residuals, layer norm | CPU / GPU |
| 04 | A small GPT | Full model trained on Shakespeare | GPU |
| 05 | Tokenization (BPE) | From characters to sub-word tokens | CPU |
| 06 | Scaling up | Bigger data, mixed precision, checkpointing | Rented cloud GPU |
| 07 | Instruction tuning | From text-continuer to assistant | GPU |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python 01-bigram/bigram.py
```

## Data

`data/tinyshakespeare.txt` contains about 1.1 MB of Shakespeare's plays, which are in the public domain. The file comes from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) repository.

## References

- Andrej Karpathy, *Neural Networks: Zero to Hero* (video series) and [nanoGPT](https://github.com/karpathy/nanoGPT)
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*
- Vaswani et al., *Attention Is All You Need* (2017)
