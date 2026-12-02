"""
Lesson 01 — The bigram language model
=====================================

A language model answers one question: given the text so far, what comes next?

The simplest possible version looks at ONE previous character only:
    P(next char | current char)
That is a "bigram" model. We build it twice:

  Part A — by counting (pure statistics, no learning)
  Part B — as a tiny neural network trained by gradient descent

Both reach essentially the same answer. The point: a neural network is just
another way to estimate a probability table — one that scales to contexts far
too large to count (which is what a GPT does).

Run:  python 01-bigram/bigram.py
"""

import torch
import torch.nn.functional as F
from pathlib import Path

torch.manual_seed(1337)  # reproducible results

# ---------------------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------------------
DATA = Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt"
text = DATA.read_text(encoding="utf-8")
print(f"Corpus: {len(text):,} characters")

# ---------------------------------------------------------------------------
# 2. Tokenize: map each distinct character to an integer
#    (Real LLMs use sub-word tokens; characters keep things transparent.)
# ---------------------------------------------------------------------------
chars = sorted(set(text))
V = len(chars)                                  # vocabulary size
stoi = {ch: i for i, ch in enumerate(chars)}    # string -> int
itos = {i: ch for ch, i in stoi.items()}        # int -> string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(f"Vocabulary: {V} characters -> {''.join(chars)!r}")
print(f"encode('Hello') = {encode('Hello')}")

data = torch.tensor(encode(text), dtype=torch.long)

# Hold out the last 10% to check the model on text it has never seen.
n = int(0.9 * len(data))
train, val = data[:n], data[n:]

# Every adjacent pair (x -> y) is one training example.
xs_train, ys_train = train[:-1], train[1:]
xs_val, ys_val = val[:-1], val[1:]


def sample(P_next, n_chars=300):
    """Generate text: start at a newline, repeatedly draw the next character."""
    idx, out = stoi["\n"], []
    for _ in range(n_chars):
        idx = torch.multinomial(P_next(idx), num_samples=1).item()
        out.append(idx)
    return decode(out)


# ===========================================================================
# PART A — Counting
# ===========================================================================
print("\n=== Part A: bigram model by counting ===")

# N[i, j] = how many times character j follows character i
N = torch.zeros((V, V), dtype=torch.float)
N.index_put_((xs_train, ys_train), torch.ones(len(xs_train)), accumulate=True)

# Normalise each row into a probability distribution.
# +1 (Laplace smoothing) avoids zero probability for unseen pairs.
P = (N + 1) / (N + 1).sum(dim=1, keepdim=True)


def nll(probs_table, xs, ys):
    """Average negative log-likelihood: the standard LLM loss.
    Lower is better. Uniform guessing would score ln(V)."""
    return -torch.log(probs_table[xs, ys]).mean().item()


print(f"Uniform-guess loss  ln(V) = {torch.log(torch.tensor(V)).item():.4f}")
print(f"Counting model loss (train) = {nll(P, xs_train, ys_train):.4f}")
print(f"Counting model loss (val)   = {nll(P, xs_val, ys_val):.4f}")

# Inspect what it learned: most likely character after 'q'
q_row = P[stoi["q"]]
print(f"Most likely after 'q': {itos[q_row.argmax().item()]!r} "
      f"(p = {q_row.max().item():.2f})")

print("\nSample from the counting model:\n" + "-" * 40)
print(sample(lambda i: P[i]))

# ===========================================================================
# PART B — The same model as a neural network
# ===========================================================================
print("\n=== Part B: bigram model as a neural network ===")

# The whole "network" is one V x V weight matrix W.
# Row i of W holds raw scores ("logits") for every possible next character.
# softmax(logits) turns scores into probabilities.
# Training adjusts W by gradient descent to minimise the same NLL loss.
W = torch.randn((V, V), requires_grad=True)

# lr is large because each step nudges only a few rows of W by a small amount.
steps, lr, batch = 2000, 50.0, 4096
for step in range(steps + 1):
    # Pick a random batch of (x, y) pairs
    ix = torch.randint(0, len(xs_train), (batch,))
    x, y = xs_train[ix], ys_train[ix]

    logits = W[x]                       # (batch, V) scores
    loss = F.cross_entropy(logits, y)   # softmax + NLL in one step

    W.grad = None
    loss.backward()                     # autograd computes dLoss/dW
    with torch.no_grad():
        W -= lr * W.grad                # one gradient-descent step

    if step % 400 == 0:
        print(f"step {step:5d}  loss {loss.item():.4f}")

with torch.no_grad():
    P_nn = F.softmax(W, dim=1)
print(f"Neural model loss (val) = {nll(P_nn, xs_val, ys_val):.4f}  "
      f"(counting model: {nll(P, xs_val, ys_val):.4f})")

print("\nSample from the neural model:\n" + "-" * 40)
print(sample(lambda i: P_nn[i]))

# ---------------------------------------------------------------------------
# Takeaway
# ---------------------------------------------------------------------------
print("""
Takeaway: both models converge to ~2.48 validation loss and produce Shakespeare-shaped
gibberish. One character of context is not enough. Counting cannot scale
beyond that (a 10-character context would need 65^10 table entries), but the
neural approach can -> Lesson 02 adds context, then attention.
""")
