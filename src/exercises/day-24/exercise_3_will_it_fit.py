"""
Day 24, Exercise 3: Will the model fit on the device?

Edge AI means running models on small devices. Whether a model fits depends
on how many parameters it has and how many bits store each one.

`transformer_parameters` (from the example model_scaling_costs.py) is given.

Your job:
  1. Finish `memory_gb` so it returns the gigabytes needed to store the weights.
  2. For each model and each precision (16-bit and 4-bit), print whether it
     fits in a phone's 8 GB of memory.
"""


def transformer_parameters(layers, width, vocab=50_000, context=2048):
    """Approximate parameter count of a GPT-style transformer.

    Each layer:  attention 4 * width^2  +  feed-forward 8 * width^2
    Embeddings:  (vocab + context) * width
    """
    return layers * 12 * width**2 + (vocab + context) * width


def memory_gb(n_parameters, bits):
    """Gigabytes needed to store n_parameters at `bits` bits each (1 GB = 1e9 bytes)."""
    # TODO 1: bits -> bytes (divide by 8) -> gigabytes (divide by 1e9).
    return 0.0


PHONE_GB = 8
models = {"small": (12, 768), "medium": (24, 2048), "large": (32, 4096)}   # (layers, width)

for name, (layers, width) in models.items():
    n = transformer_parameters(layers, width)
    print(f"{name}: {n / 1e9:.2f} billion parameters")
    # TODO 2: for bits in (16, 4): compute memory_gb(n, bits) and print the size
    #         followed by "fits" if it is at most PHONE_GB, otherwise "too big".
