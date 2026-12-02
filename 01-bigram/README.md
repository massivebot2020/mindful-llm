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

## Worked examples

All the numbers below come from `examples.py`. Run it yourself and you should get the same values.

### 1. Counting by hand

In the corpus `"to be or not to be"`, the letter `o` appears 4 times with something after it: twice before a space, once before `r` and once before `t`.

| Next character | Count | P(next \| 'o') |
|---|---|---|
| space | 2 | 2/4 = **0.50** |
| `r` | 1 | 1/4 = 0.25 |
| `t` | 1 | 1/4 = 0.25 |

That's the entire model: one such row for each of the 65 characters.

### 2. What the model learned from Shakespeare

| After | Most likely next characters |
|---|---|
| `T` | `h` 0.46, `o` 0.14, `E` 0.08 |
| `q` | `u` 0.90, with everything else close to 0 |
| space | `t` 0.14, `a` 0.08, `s` 0.07 |
| newline | newline 0.18, `T` 0.10, `A` 0.09 |

The model has discovered English spelling rules (*q is followed by u*, *T is usually followed by h*) and the layout of a play (a blank line, then a speaker's name in capitals), purely by counting.

### 3. Scoring words

The probability of a word is the product of its pair probabilities, so we add their logs:

| Word | log P | P |
|---|---|---|
| `the` | −5.31 | 5.0 × 10⁻³ |
| `thee` | −8.53 | 2.0 × 10⁻⁴ |
| `king` | −11.96 | 6.4 × 10⁻⁶ |
| `kxng` | −23.63 | 5.5 × 10⁻¹¹ |
| `qxz` | −23.66 | 5.3 × 10⁻¹¹ |

Changing one letter of `king` to `x` makes it about 100,000 times less likely. This is exactly how a language model "knows" what valid text looks like.

### 4. Why smoothing matters

Without the `+1`, **187 character pairs** in the validation text never occurred in training. Each gets probability 0, log 0 = −∞, and the validation loss becomes **infinite**. With smoothing the loss is 2.48. A model must never be absolutely certain that something is impossible.

### 5. The learning rate

| lr | Loss at steps 0 → 200 → 1000 → 2000 | Validation |
|---|---|---|
| 1 | 4.75 → 3.76 → 2.95 → 2.74 | 2.75, too slow, not yet converged |
| **50** | 4.75 → 2.50 → 2.47 → 2.47 | **2.50, converges** |
| 200 | 4.75 → 2.64 → 2.70 → 2.58 | 2.72, overshoots and bounces around |

### 6. Greedy decoding loops

If you always pick the single most likely next character, starting from `T`, you get:

```
The the the the the the the the
```

T→h→e→space→t→h→e… is a cycle with nothing to break it. That's why `bigram.py` **samples** at random from the distribution instead. Real chatbots do the same, controlled by a "temperature" setting.

## Try this

1. Score a name of your choice, e.g. `log_prob(" romeo ")`. Is it more or less English-like than `king`?
2. Replace `+1` with `+0.01` in the smoothing. Does the validation loss go up or down?
3. Train on a different text (any `.txt` file) and compare which characters follow `T`.

## Run

```bash
python 01-bigram/bigram.py      # the lesson
python 01-bigram/examples.py    # the worked examples
```

The full output of each script is shown at the bottom of this page.

**Next:** Lesson 02 gives the model a longer context and introduces self-attention.
