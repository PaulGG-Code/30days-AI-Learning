"""
Lesson 63, Exercise 4: Spend a parameter budget

The lesson's example counted the parameters of a model from its sizes alone.
Here you turn the question round: you have a budget of 30 million parameters.
How wide can the model be if it has 2 blocks? 4? 8? 16? 32? And how much of the
budget goes into the embedding table in each case?

The model is modern-style: one tied embedding table, no position table (the
next lesson removes it), no biases, RMS norm with a gain only, and a gated
feed-forward layer with hidden size 8 * d_model // 3.

The script runs as it is, but count_parameters only counts the embedding table,
so every "model" looks as if it were all embedding.
"""


def count_parameters(vocab_size, d_model, n_blocks):
    """Modern-style model: tied embedding, no position table, no biases."""
    d = d_model
    return {
        "embedding": vocab_size * d,
        # TODO 1: fill in the other three groups (see the lesson's count_parameters):
        #   attention:     four d x d matrices per block
        #   feed-forward:  three matrices per block, d x hidden, d x hidden, hidden x d,
        #                  with hidden = 8 * d // 3
        #   normalisation: one gain vector of length d per norm; two norms per block
        #                  plus the final one
        "attention": 0,
        "feed-forward": 0,
        "normalisation": 0,
    }


def widest_that_fits(vocab_size, n_blocks, budget):
    """The largest d_model (a multiple of 8) whose total stays within the budget."""
    # TODO 2: start from d_model = 8 and keep adding 8 for as long as the total
    #         for d_model + 8 is still within the budget. Return the last one that fits.
    return 64                                     # placeholder


budget = 30_000_000
for vocab_size in (32_000, 8_000):
    print(f"Budget {budget:,} parameters, vocabulary {vocab_size:,}")
    print("  blocks  d_model       total  embedding share  parameters in blocks")
    for n_blocks in (2, 4, 8, 16, 32):
        d_model = widest_that_fits(vocab_size, n_blocks, budget)
        count = count_parameters(vocab_size, d_model, n_blocks)
        total = sum(count.values())
        in_blocks = count["attention"] + count["feed-forward"]
        print(f"  {n_blocks:>6}  {d_model:>7}  {total:>10,}  {100 * count['embedding'] / total:>14.1f}%"
              f"  {in_blocks:>20,}")
    print()
