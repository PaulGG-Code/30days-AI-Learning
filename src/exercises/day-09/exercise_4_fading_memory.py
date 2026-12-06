"""
Day 9, Exercise 4: How long does a memory last?

A very simple memory cell keeps a fraction `keep` of what it held before and
adds the new input:
    memory_t = keep * memory_(t-1) + x_t
This is the heart of an LSTM's cell state, where the forget gate plays the
role of `keep`. Your job: write the loop, then see how much of an important
first input survives 30 steps for different values of `keep`.
"""


def run_memory(inputs, keep):
    """Process the inputs one by one and return the final memory value."""
    memory = 0.0
    # TODO: for each x in inputs, update memory with the rule from the docstring
    return memory


# One important signal at the very first step, followed by 29 steps of silence
inputs = [1.0] + [0.0] * 29

print(f"{'keep':>6}{'memory of first input after 30 steps':>40}")
for keep in [0.5, 0.9, 0.99, 1.0]:
    print(f"{keep:>6}{run_memory(inputs, keep):>40.6f}")
