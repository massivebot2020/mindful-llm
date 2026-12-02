# Lesson 01 — The bigram language model

**Goal:** understand what a language model *is* before touching neural networks.

## The idea

A language model estimates **P(next token | previous tokens)**. Generating text is just sampling from that distribution, appending the result, and repeating.

A **bigram** model uses only the single previous character:

    P(next | current)  →  a 65 × 65 probability table

## What the script does

| Step | Concept |
|---|---|
| Tokenize | Each of the 65 distinct characters becomes an integer. Real LLMs use ~50k–200k sub-word tokens instead. |
| Part A — Counting | Count how often each character follows each other one, then normalise each row. This is a maximum-likelihood estimate. |
| Loss | Average **negative log-likelihood** (cross-entropy). Uniform guessing scores ln(65) ≈ 4.17. |
| Part B — Neural net | One 65 × 65 weight matrix, softmax, and gradient descent on the same loss. It learns the same table. |

## Results (CPU, ~5 seconds)

| Model | Validation loss |
|---|---|
| Uniform guess | 4.17 |
| Counting | 2.48 |
| Neural network | 2.50 |

Both produce text that looks like Shakespeare from a distance but is gibberish up close. One character of context is not enough.

## Why bother with Part B?

Counting stops working once the context grows: a 10-character context would need 65¹⁰ ≈ 10¹⁸ table entries. A neural network **generalises** instead of storing every case, and that is the only reason GPT-scale models are possible.

## Physics analogy

- Softmax is the Boltzmann distribution with logits as negative energies: p ∝ e^(−E/kT), with T = 1.
- Cross-entropy loss is the negative log-likelihood you would minimise when fitting any model to data.

## Try this

1. Change `lr` to `1.0` and watch training stall. Then try `200`.
2. Remove the `+1` smoothing and see what happens to the validation loss.
3. Print `P[stoi['T']]` and read which characters follow a capital T.

## Run

```bash
python 01-bigram/bigram.py
```

**Next:** Lesson 02 gives the model a longer context and introduces self-attention.
