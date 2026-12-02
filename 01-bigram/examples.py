"""
Lesson 01 — Worked examples
===========================
Small experiments that make the bigram model concrete.
Run:  python 01-bigram/examples.py
"""

import torch
import torch.nn.functional as F
from collections import Counter
from pathlib import Path

torch.manual_seed(1337)
text = (Path(__file__).resolve().parent.parent / "data" / "tinyshakespeare.txt").read_text()
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

data = torch.tensor([stoi[c] for c in text])
n = int(0.9 * len(data))
xt, yt = data[:n - 1], data[1:n]          # training pairs
xv, yv = data[n:-1], data[n + 1:]         # validation pairs

N = torch.zeros((V, V))
N.index_put_((xt, yt), torch.ones(len(xt)), accumulate=True)
P = (N + 1) / (N + 1).sum(1, keepdim=True)   # smoothed bigram table


# ---------------------------------------------------------------------------
print("Example 1 — Counting by hand on a tiny corpus")
# ---------------------------------------------------------------------------
toy = "to be or not to be"
counts = Counter(zip(toy, toy[1:]))
after_o = {b: n for (a, b), n in counts.items() if a == "o"}
total = sum(after_o.values())
print(f"  corpus: {toy!r}")
print(f"  characters that follow 'o': {after_o}")
for ch, k in after_o.items():
    print(f"    P({ch!r} | 'o') = {k}/{total} = {k / total:.2f}")


# ---------------------------------------------------------------------------
print("\nExample 2 — What follows a given character in Shakespeare?")
# ---------------------------------------------------------------------------
for ch in ["T", "q", " ", "\n"]:
    p, idx = P[stoi[ch]].topk(5)
    top = ", ".join(f"{itos[i.item()]!r} {q.item():.2f}" for q, i in zip(p, idx))
    print(f"  after {ch!r:5}: {top}")


# ---------------------------------------------------------------------------
print("\nExample 3 — Scoring words: how plausible is each spelling?")
# ---------------------------------------------------------------------------
def log_prob(s):
    """log P(s) = sum of log P(next | current) over adjacent pairs."""
    return sum(torch.log(P[stoi[a], stoi[b]]).item() for a, b in zip(s, s[1:]))

for w in ["the", "thee", "king", "kxng", "qxz"]:
    lp = log_prob(" " + w + " ")       # surround with spaces = a whole word
    print(f"  {w!r:7} log P = {lp:7.2f}   P = {torch.exp(torch.tensor(lp)).item():.1e}")


# ---------------------------------------------------------------------------
print("\nExample 4 — Why smoothing matters")
# ---------------------------------------------------------------------------
P_raw = N / N.sum(1, keepdim=True)          # no +1
zero = (P_raw[xv, yv] == 0).sum().item()
loss_raw = -torch.log(P_raw[xv, yv]).mean().item()
print(f"  validation pairs never seen in training: {zero}")
print(f"  validation loss without smoothing: {loss_raw}")
print(f"  validation loss with +1 smoothing:  {-torch.log(P[xv, yv]).mean().item():.3f}")


# ---------------------------------------------------------------------------
print("\nExample 5 — The learning rate decides whether training works")
# ---------------------------------------------------------------------------
for lr in [1.0, 50.0, 200.0]:
    torch.manual_seed(1337)
    W = torch.randn((V, V), requires_grad=True)
    trace = []
    for step in range(2001):
        ix = torch.randint(0, len(xt), (4096,))
        loss = F.cross_entropy(W[xt[ix]], yt[ix])
        W.grad = None
        loss.backward()
        with torch.no_grad():
            W -= lr * W.grad
        if step in (0, 200, 1000, 2000):
            trace.append(f"{loss.item():.2f}")
    with torch.no_grad():
        val = F.cross_entropy(W[xv], yv).item()
    print(f"  lr = {lr:5}: loss at steps 0/200/1000/2000 = {' -> '.join(trace)}   val = {val:.3f}")


# ---------------------------------------------------------------------------
print("\nExample 6 — Greedy generation gets stuck in a loop")
# ---------------------------------------------------------------------------
idx, out = stoi["T"], "T"
for _ in range(30):
    idx = P[idx].argmax().item()      # always pick the single most likely
    out += itos[idx]
print(f"  greedy from 'T': {out!r}")
print("  (sampling, as in bigram.py, avoids this by drawing at random)")
