"""
Day 18, Exercise 3: A LoRA update in numpy

LoRA freezes a big weight matrix W and learns two thin matrices instead:
B (d x r) and A (r x d). The model then uses W + B @ A.
Build the pieces and count how many numbers have to be trained.
"""
import numpy as np

rng = np.random.default_rng(0)
d = 512   # W has d rows and d columns
r = 8     # the LoRA rank

W = rng.normal(size=(d, d))   # the frozen, pre-trained weights

# TODO 1: create the LoRA matrices.
#         A has shape (r, d) and starts with small random numbers
#         (rng.normal(scale=0.01, size=...)); B has shape (d, r) and starts as zeros.
A = np.zeros((1, d))  # placeholder
B = np.zeros((d, 1))  # placeholder

# TODO 2: count the numbers in W (full fine-tuning) and in A and B together (LoRA).
#         Hint: every numpy array has a .size
full_parameters = 0   # placeholder
lora_parameters = 0   # placeholder

x = rng.normal(size=d)   # an input vector passing through the layer

# TODO 3: compute the layer output with the adapter: (W + B @ A) @ x
output_with_adapter = np.zeros(d)  # placeholder

print("Shapes: A", A.shape, " B", B.shape)
print("Trainable numbers, full fine-tuning:", full_parameters)
print("Trainable numbers, LoRA:            ", lora_parameters)
if full_parameters:
    print(f"LoRA trains {100 * lora_parameters / full_parameters:.1f}% as many numbers")
print("Before training, adapter output equals the original output:",
      np.allclose(output_with_adapter, W @ x))
