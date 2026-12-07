"""
Lesson 64, Exercise 3: RoPE with complex numbers

Many implementations of rotary position embeddings do not write out the cosines
and sines. They treat each pair of dimensions (a, b) as ONE complex number
a + bi, and use the fact that multiplying a complex number by e^(i * angle)
turns it by that angle. Same rotation, fewer lines.

Your job: write rotate_complex so that it gives the same result as the lesson's
rotate, then run four checks. The script runs as it is, but rotate_complex is a
placeholder that returns its input unchanged (no rotation at all).
"""
import numpy as np

rng = np.random.default_rng(0)
head_size = 8


def rotate(x, positions):
    """The lesson's version: rotate pair i of every row by angle = position * speed of pair i."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = first * cos - second * sin
    out[..., 1::2] = first * sin + second * cos
    return out


def rotate_complex(x, positions):
    """The same rotation, with each pair treated as one complex number."""
    size = x.shape[-1]
    speeds = 10000.0 ** (-np.arange(0, size, 2) / size)
    angles = np.outer(positions, speeds)                     # (T, size / 2)
    # TODO 1: build z, the complex version of x: z = (even columns) + 1j * (odd columns).
    # TODO 2: multiply z by np.exp(1j * angles). That is the rotation.
    # TODO 3: write the result back into a real array of the same shape as x:
    #         even columns <- z.real, odd columns <- z.imag. Return it.
    return x                                                 # placeholder: no rotation


T = 6
Q = rng.normal(0, 1, (T, head_size))          # one query vector per position
K = rng.normal(0, 1, (T, head_size))          # one key vector per position
positions = np.arange(T)

gap = np.abs(rotate_complex(Q, positions) - rotate(Q, positions)).max()
print(f"1. largest difference from the lesson's rotate: {gap:.1e}")

scores = rotate_complex(Q, positions) @ rotate_complex(K, positions).T
shifted = rotate_complex(Q, positions + 1000) @ rotate_complex(K, positions + 1000).T
print(f"2. shift every position by 1000: scores change by at most {np.abs(shifted - scores).max():.1e}")

plain = Q @ K.T
print(f"3. diagonal (offset 0) scores equal the unrotated ones: "
      f"largest difference {np.abs(np.diag(scores) - np.diag(plain)).max():.1e}")
print(f"   off-diagonal scores differ from the unrotated ones by up to "
      f"{np.abs(scores - plain).max():.3f}")

# Check 4 is already complete. It shows the whole of RoPE as one line of complex arithmetic:
# score = real part of the sum over pairs of  q * conj(k) * e^(i * offset * speed).
zq = Q[4, 0::2] + 1j * Q[4, 1::2]             # query at position 4, as 4 complex numbers
zk = K[1, 0::2] + 1j * K[1, 1::2]             # key at position 1
speeds = 10000.0 ** (-np.arange(0, head_size, 2) / head_size)
one_line = np.sum(zq * np.conj(zk) * np.exp(1j * (4 - 1) * speeds)).real
print(f"4. score(4, 1) from the table {scores[4, 1]:.6f}, from the one-line formula {one_line:.6f}")
