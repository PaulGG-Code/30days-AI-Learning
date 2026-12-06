"""
Day 16, Exercise 4: Make training examples the GPT way and the BERT way

Both kinds of model learn from plain text with no human labels. The difference is
what gets hidden. From one sentence, build:
  - causal language modelling examples (decoder-only): words so far -> next word
  - one masked language modelling example (encoder-only): sentence with a hidden
    word -> the hidden word
"""
sentence = "the explorer followed the river to the sea"
tokens = sentence.split()


def causal_examples(tokens):
    """Return a list of (context, target) pairs, one for every word except the first."""
    examples = []
    # TODO 1: for each position i from 1 to the end, the context is tokens[:i]
    #         and the target is tokens[i]. Append (context, target) to examples.
    return examples


def masked_example(tokens, position):
    """Return (masked_tokens, target): the word at `position` replaced by "[MASK]"."""
    # TODO 2: copy the list, remember the word at `position`, and replace it.
    return list(tokens), "?"  # placeholder: nothing is hidden


print("Causal language modelling (predict the next word):")
if not causal_examples(tokens):
    print("   (no examples yet)")
for context, target in causal_examples(tokens):
    print(f"   {' '.join(context):42} -> {target}")

position = 4  # hide the fifth word
masked_tokens, target = masked_example(tokens, position)
print("\nMasked language modelling (fill in the blank):")
print(f"   {' '.join(masked_tokens)} -> {target}")
