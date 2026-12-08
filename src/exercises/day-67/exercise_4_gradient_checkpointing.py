"""
Lesson 67, Exercise 4: Gradient checkpointing for real

The lesson's estimator CLAIMED that gradient checkpointing saves memory. Here
you make it happen on a small numpy network: 16 layers, each one
    h_next = tanh(h @ W)
Normal backpropagation keeps all 16 layer inputs. Checkpointed backpropagation
keeps only every k-th input and recomputes the others when it needs them.

The script runs as it is, but `checkpointed_backward` is a placeholder that
calls the ordinary version, so it saves nothing.
"""
import numpy as np

rng = np.random.default_rng(0)
LAYERS, WIDTH, BATCH = 16, 32, 64
weights = [rng.normal(0, 1.0 / np.sqrt(WIDTH), (WIDTH, WIDTH)) for _ in range(LAYERS)]
x = rng.normal(size=(BATCH, WIDTH))
forward_calls = 0                                # how many layers we have computed


def layer(h, W):
    global forward_calls
    forward_calls += 1
    return np.tanh(h @ W)


def layer_backward(h_in, h_out, W, d_out):
    """From a layer's input, its output and the gradient at its output:
    (gradient of W, gradient at the layer's input)."""
    d_pre = d_out * (1 - h_out ** 2)             # tanh'(z) = 1 - tanh(z)**2
    return h_in.T @ d_pre, d_pre @ W.T


def ordinary_backward():
    """Keep every activation. Returns (gradients, most arrays held at once)."""
    hs = [x]                                     # hs[i] is the input of layer i
    for W in weights:
        hs.append(layer(hs[-1], W))              # every activation is stored
    d = hs[-1]                                   # loss = 0.5 * sum(h ** 2), so d(loss)/dh = h
    grads = [None] * LAYERS
    for i in reversed(range(LAYERS)):
        grads[i], d = layer_backward(hs[i], hs[i + 1], weights[i], d)
    return grads, len(hs)


def checkpointed_backward(k):
    """Keep only the input of every k-th layer. Returns (gradients, most arrays held at once)."""
    # TODO 1: forward pass. Keep h only when the layer index is a multiple of k
    #         (a dictionary {layer index: h} is convenient). Keep the final output
    #         in a variable d, as above: it starts the backward pass.
    # TODO 2: backward pass, one segment of k layers at a time, from the last
    #         segment to the first. For a segment starting at layer s:
    #           a. rebuild hs = [checkpoint s, ...] for layers s .. s+k-1 by calling
    #              `layer` (so that the extra work is counted);
    #           b. backpropagate through those k layers with `layer_backward`;
    #           c. let the rebuilt list go before the next segment.
    # TODO 3: return the gradients and the largest number of arrays held at any
    #         moment: all the checkpoints plus the k arrays rebuilt for one segment.
    return ordinary_backward()


forward_calls = 0
reference, held = ordinary_backward()
print(f"ordinary backpropagation : holds {held} arrays, computes {forward_calls} layers")

print(f"\n{'k':>3}{'arrays held':>13}{'layers computed':>17}{'largest gradient difference':>30}")
for k in [1, 2, 4, 8, 16]:
    forward_calls = 0
    grads, held = checkpointed_backward(k)
    worst = max(np.abs(g - r).max() for g, r in zip(grads, reference))
    print(f"{k:>3}{held:>13}{forward_calls:>17}{worst:>30.1e}")
