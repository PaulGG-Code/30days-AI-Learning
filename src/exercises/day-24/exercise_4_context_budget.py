"""
Day 24, Exercise 4: How long an input can we afford?

Attention compares every token with every other token, so an input of n
tokens needs n * n comparisons per attention layer.

Suppose our hardware budget allows 400 million comparisons per layer.

Your job:
  1. Finish `attention_pairs`.
  2. Print the table for the given input lengths, marking each as "ok" or
     "over budget".
  3. Find the longest input (in whole tokens) that stays within the budget.
     Then answer: if the budget doubles, does the longest input double?
"""

BUDGET = 400_000_000


def attention_pairs(n_tokens):
    """Number of token-to-token comparisons for an input of n_tokens."""
    # TODO 1: every token is compared with every token.
    return 0


for n_tokens in [1_000, 5_000, 10_000, 20_000, 40_000]:
    pairs = attention_pairs(n_tokens)
    # TODO 2: print n_tokens, pairs, and "ok" or "over budget".
    print(n_tokens, pairs, "TODO")

# TODO 3: compute the longest input within BUDGET and within 2 * BUDGET.
# Hint: n * n <= budget  means  n <= budget ** 0.5. Use int() to round down.
longest = 0
longest_double = 0

print(f"Longest input within the budget:        {longest:,} tokens")
print(f"Longest input with double the budget:   {longest_double:,} tokens")
if longest:
    print(f"Doubling the budget multiplies the length by {longest_double / longest:.2f}")
