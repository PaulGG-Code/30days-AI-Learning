"""
Lesson 63, Exercise 3: Write RMS normalisation and test what it does and does not do

The lesson replaced layer normalisation by RMS normalisation. Here you write
rms_norm yourself and run five small tests that show its properties:

  1. every output row has root mean square 1
  2. multiplying the input by 10 changes (almost) nothing
  3. on input whose mean is already 0, it equals layer norm
  4. adding a constant to the input: layer norm ignores it, RMS norm does not
  5. the learned gain sets the size of the output

The script runs as it is, but rms_norm is a placeholder that returns its input
unchanged, so the tests print the wrong numbers.
"""
import numpy as np

rng = np.random.default_rng(0)


def layer_norm(x, gain, bias):
    """Lesson 40: subtract the mean, divide by the spread, then a learned gain and bias."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gain * (x - mean) / np.sqrt(var + 1e-5) + bias


def rms_norm(x, gain):
    # TODO: divide each row of x by its root mean square, then multiply by gain.
    #       root mean square of a row = sqrt(mean of the squared entries).
    #       Use axis=-1 and keepdims=True so that it works on a (T, d_model) array,
    #       and add 1e-5 inside the square root so that a row of zeros cannot divide by zero.
    return x                                      # placeholder: does nothing


def rms(x):
    return np.sqrt(np.mean(x ** 2, axis=-1))


d_model = 16
x = rng.normal(0.5, 2.0, (5, d_model))            # 5 positions, 16 numbers each, mean not zero
gain, bias = np.ones(d_model), np.zeros(d_model)

out = rms_norm(x, gain)
print("1. rms of each input row :", np.round(rms(x), 3))
print("   rms of each output row:", np.round(rms(out), 3))

bigger = rms_norm(10 * x, gain)
print(f"2. input multiplied by 10: output changes by at most {np.abs(bigger - out).max():.1e}")

centred = x - x.mean(axis=-1, keepdims=True)
gap = np.abs(rms_norm(centred, gain) - layer_norm(centred, gain, bias)).max()
print(f"3. mean-zero input: largest difference from layer norm {gap:.1e}")

shifted = x + 3.0
print(f"4. add 3 to every entry: layer norm output moves by "
      f"{np.abs(layer_norm(shifted, gain, bias) - layer_norm(x, gain, bias)).max():.3f}, "
      f"RMS norm output moves by {np.abs(rms_norm(shifted, gain) - out).max():.3f}")

learned = rms_norm(x, np.full(d_model, 0.5))
print(f"5. with every gain set to 0.5, the output rms is {rms(learned)[0]:.3f}")
