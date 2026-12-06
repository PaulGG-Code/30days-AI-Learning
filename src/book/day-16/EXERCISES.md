These exercises practise telling the three model families apart: which family suits which job, what each one is trained to predict, and how the causal mask makes a decoder a decoder.

## Exercise 1: Choose a family for the job

For each job, say whether you would start with an encoder-only, a decoder-only or an encoder-decoder model, and give a one-sentence reason.

1. A mail server must label 50 million emails a day as spam or not spam, as cheaply as possible.
2. A writing assistant that continues a story from the user's opening paragraph.
3. A dedicated system that turns German sentences into English sentences and does nothing else.

<details>
<summary>Show answer</summary>

1. **Encoder-only.** The job is to understand a text that is given in full and output a label. No text has to be written, and a small encoder is fast and cheap enough to run millions of times.
2. **Decoder-only.** The job is to generate new text that continues what came before, which is exactly what a decoder is trained to do.
3. **Encoder-decoder.** The input and the output are two different sequences: the encoder reads the whole German sentence in both directions, and the decoder writes the English one while attending to it. (A large decoder-only model can translate too, but for a dedicated translator the encoder-decoder shape is the natural fit.)

</details>

## Exercise 2: Which words can it see?

Take the sentence "The river flows to the sea".

1. A BERT-style model is trained on "The river [MASK] to the sea". Which words can it use to guess the hidden word?
2. A GPT-style model is trained to predict the word after "The river". Which words can it use?
3. Use your two answers to explain why the first kind of model is good at understanding a given text and the second at writing new text.

<details>
<summary>Show answer</summary>

1. All the visible words on both sides: "The", "river", "to", "the", "sea". This is the masked language modelling objective, and the attention is bidirectional.
2. Only "The" and "river", the words to the left. The causal mask hides everything after the position being predicted. This is the causal language modelling objective.
3. Seeing both sides gives the encoder the fullest picture of each word in a finished text, which is what classification, search and question answering need. But a model that relies on the words to the right cannot write, because when you are writing the words to the right do not exist yet. The decoder only ever learned to work from the left, so it can keep producing the next word for as long as you like.

</details>

## Exercise 3: Build the causal mask

Open the "Run it" tab and pick `exercise_3_causal_mask.py` from the file list. It has four words and a table of attention scores that are all equal. As it stands, every word may look at every word, so all weights are 0.25.

Complete `causal_mask()` so that row `i` is allowed to look only at columns `0` to `i`, then use the mask in `masked_attention_weights()` to set the scores of forbidden positions to minus infinity before the softmax. You are done when the mask is a triangle of ones and the first word puts weight 1.00 on itself.

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=2, suppress=True)

words = ["once", "upon", "a", "time"]
n = len(words)

# Raw attention scores before softmax (all equal here, to make the effect easy to see)
scores = np.ones((n, n))


def causal_mask(n):
    """Return an n x n table of True/False: True where looking is ALLOWED."""
    return np.tril(np.ones((n, n))) == 1


def masked_attention_weights(scores, mask):
    scores = np.where(mask, scores, -np.inf)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


mask = causal_mask(n)
print("Mask (1 = may look):")
print(mask.astype(int))
print("Attention weights:")
print(masked_attention_weights(scores, mask))
```

Expected output:

```
Mask (1 = may look):
[[1 0 0 0]
 [1 1 0 0]
 [1 1 1 0]
 [1 1 1 1]]
Attention weights:
[[1.   0.   0.   0.  ]
 [0.5  0.5  0.   0.  ]
 [0.33 0.33 0.33 0.  ]
 [0.25 0.25 0.25 0.25]]
```

Each row spreads its attention equally over the words it is allowed to see: the first word sees only itself, the second sees two words, and so on. The zeros above the diagonal are future words. Minus infinity works because the softmax turns it into exactly 0, and the remaining weights still sum to 1.

</details>

## Exercise 4: Make training examples the GPT way and the BERT way

Open the "Run it" tab and pick `exercise_4_training_examples.py`. Both families learn from plain text without human labels; the difference is what gets hidden. As it stands, the script prints "(no examples yet)" and a sentence with nothing masked.

Complete `causal_examples()` so it returns one (context, target) pair for every word after the first: the words so far, and the word that comes next. Complete `masked_example()` so it replaces the word at the given position with `[MASK]` and returns the hidden word as the target. You are done when one sentence of eight words gives seven next-word examples and one fill-in-the-blank example.

<details>
<summary>Show answer</summary>

```python
sentence = "the explorer followed the river to the sea"
tokens = sentence.split()


def causal_examples(tokens):
    """Return a list of (context, target) pairs, one for every word except the first."""
    examples = []
    for i in range(1, len(tokens)):
        examples.append((tokens[:i], tokens[i]))
    return examples


def masked_example(tokens, position):
    """Return (masked_tokens, target): the word at `position` replaced by "[MASK]"."""
    masked = list(tokens)
    target = masked[position]
    masked[position] = "[MASK]"
    return masked, target


print("Causal language modelling (predict the next word):")
if not causal_examples(tokens):
    print("   (no examples yet)")
for context, target in causal_examples(tokens):
    print(f"   {' '.join(context):42} -> {target}")

position = 4  # hide the fifth word
masked_tokens, target = masked_example(tokens, position)
print("\nMasked language modelling (fill in the blank):")
print(f"   {' '.join(masked_tokens)} -> {target}")
```

Expected output:

```
Causal language modelling (predict the next word):
   the                                        -> explorer
   the explorer                               -> followed
   the explorer followed                      -> the
   the explorer followed the                  -> river
   the explorer followed the river            -> to
   the explorer followed the river to         -> the
   the explorer followed the river to the     -> sea

Masked language modelling (fill in the blank):
   the explorer followed the [MASK] to the sea -> river
```

Look at the third and sixth causal examples: the target is "the" both times, but the context differs. And in the masked example the model may use "to the sea" on the right to guess "river", which a decoder never could. This is also why pre-training needs no labelled data: the text itself supplies both the question and the answer.

</details>
