These exercises practise the diffusion recipe from this lesson: reasoning about why it works in small steps, writing the sampling loop yourself, and steering what the model generates.

## Exercise 1: One giant step

A friend has trained the lesson's noise-predicting network and finds the 100-step sampling loop slow. "The network predicts the noise," they say, "so I will start from pure noise, ask the network once for the noise at the last step, subtract all of it in one go, and be done." Predict what the generated points will look like, and explain why. What would the equivalent result be for an image generator?

<details>
<summary>Show answer</summary>

The points will collapse towards the middle of the data, a blob around the centre between the two moons, with no crescents.

At the last step a point is almost pure noise: the lesson's table shows only 0.07 of the signal left. Such a point carries almost no information about where on the moons it came from. The network was trained to minimise squared error, and when the input says almost nothing, the prediction that minimises squared error is the one consistent with the average of all the places the point could have come from. Subtracting the predicted noise in one step therefore lands every point near the average of the data. The average of two crescents is a spot in the empty space between them, where no real point lies.

For an image generator the equivalent is a blurry, greyish average picture: roughly what you would get by averaging many training images. Averages of sharp things are not sharp.

Small steps fix this because each one only has to make a small, well-determined correction. After a few steps the point has drifted slightly towards one moon, that slight preference is now visible to the network at the next step, and the choice sharpens gradually. This is why practical samplers that use fewer steps still use several, with carefully designed update rules, and do not jump once.

</details>

## Exercise 2: The red bicycle

You ask a text-to-image generator for "a red bicycle leaning against a blue door". With the guidance setting low, the images are attractive and varied, but half of them show a red door, or a bicycle with no door at all. You turn guidance up as far as it goes. Now every image has a red bicycle and a blue door, but the colours are harsh, the images look almost identical to each other, and some have odd distortions. Using the mechanism described in the lesson, explain both results. What would you do next?

<details>
<summary>Show answer</summary>

**Low guidance.** At each step the denoiser predicts the noise given the prompt, and the prompt is only one influence on that prediction. The model learned from captions that describe images loosely, so "red", "blue", "bicycle" and "door" each nudge the result without strictly binding which colour goes with which object. With little guidance the sampler mostly follows what makes a plausible image in general, which gives variety and natural-looking results, and the prompt's details are followed only some of the time.

**High guidance.** Guidance compares the prediction with the prompt against the prediction without it, and pushes the sample further along the difference. Turned up, every step is pushed hard towards "whatever makes this more like the prompt". That makes the prompt's content appear reliably, but it also pushes every sample towards the same most prompt-like image, so variety collapses, and it drives pixel values to extremes the model rarely saw in training, which shows up as harsh colours and distortions.

**Next.** Choose a middle setting and generate several images with different seeds, then pick. Guidance is a trade between following the prompt and keeping images natural and varied, and neither end is right. If the binding of colours to objects still fails, change the prompt (for example, describe one object per phrase) instead of raising guidance further. And if the picture must be exactly right, as for a product photo, a generator may be the wrong tool.

</details>

## Exercise 3: Write the sampler

Open the "Run it" tab and pick `exercise_3_write_the_sampler.py` from the file list. The data, the noise schedule and the trained network are all provided. The reverse process is missing: as given, the "generated" points are just the starting noise, so the script reports an average distance to the nearest real point of about 0.29 and the plot shows an orange blob. Write the loop that walks from step `T - 1` down to step 0, removing the predicted noise at each step and adding a little fresh noise on every step but the last. The formulas are in the TODO comment and in the lesson. You are done when the reported distance falls below 0.05 and the orange points trace two crescents.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 46, Exercise 3: Write the sampler

Everything up to and including training is done for you: the two-moons data,
the noise schedule, and a small network trained to predict the added noise.
Your job is the reverse process that turns pure noise into new points.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(0)

# --- Data and noise schedule (as in the lesson) ---------------------------------
data, _ = make_moons(n_samples=2000, noise=0.05, random_state=0)
data = (data - data.mean(axis=0)) / data.std(axis=0)

T = 100
betas = np.geomspace(0.0005, 0.3, T)      # noise added at each step
kept = np.cumprod(1 - betas)              # share of the signal left after step t


def add_noise(points, t):
    """Jump to step t. Returns the noisy points and the noise that was added."""
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise


def features(points, t):
    """The network's input: the noisy point and the step scaled to 0..1."""
    return np.column_stack([points, np.asarray(t) / T])


# --- Training (as in the lesson) -------------------------------------------------
net = MLPRegressor(hidden_layer_sizes=(48, 48), batch_size=100,
                   learning_rate_init=0.01, random_state=0)
for epoch in range(160):
    t = rng.integers(0, T, size=len(data))
    noisy, noise = add_noise(data, t)
    net.partial_fit(features(noisy, t), noise)
print("Network trained.")

# --- The reverse process ---------------------------------------------------------
N = 500
x = rng.standard_normal((N, 2))           # start from pure noise
for t in range(T - 1, -1, -1):            # t = 99, 98, ..., 0
    predicted_noise = net.predict(features(x, np.full(N, t)))
    # Remove this step's share of the predicted noise and undo the shrinking.
    x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted_noise) / np.sqrt(1 - betas[t])
    if t > 0:
        # Add back a little fresh noise on every step except the last.
        variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
        x = x + np.sqrt(variance) * rng.standard_normal((N, 2))
generated = x

# --- Check ------------------------------------------------------------------------
gap = pairwise_distances(generated, data).min(axis=1).mean()
print(f"Average distance from a generated point to the nearest real point: {gap:.3f}")
print("(pure noise scores between 0.25 and 0.30; fresh real points score about 0.02)")

plt.figure(figsize=(5, 4))
plt.scatter(data[:, 0], data[:, 1], s=3, color="lightgray", label="real")
plt.scatter(generated[:, 0], generated[:, 1], s=3, color="tab:orange", label="generated")
plt.legend(markerscale=4)
plt.title("Generated points against real data")
plt.show()
```

Expected output:

```text
Network trained.
Average distance from a generated point to the nearest real point: 0.028
(pure noise scores between 0.25 and 0.30; fresh real points score about 0.02)
```

The distance drops from about 0.29 to 0.028, close to the 0.02 that fresh real points score. Three things are easy to get wrong. The loop must run backwards, from the noisiest step to the cleanest. The network must be told the step, the same value for all 500 points, which is what `np.full(N, t)` provides. And the fresh noise must be skipped on the final step: adding it there leaves every point slightly off the moons.

Try removing the fresh noise altogether (delete the `if t > 0` block). The points still head towards the moons, but they bunch together along the middle of each crescent instead of spreading across its width, because nothing keeps the variety alive.

</details>

## Exercise 4: Steer the generator with a label

Open the "Run it" tab and pick `exercise_4_steer_with_a_label.py`. This extends exercise 3 with conditioning. Every real point carries a label, 0 for the upper moon and 1 for the lower one, and `generate(wanted)` is supposed to produce points on the requested moon only. As given, the network never sees the label, so each request produces both moons and only about half the points land on the right one. Complete the two TODOs: add the label as a third input to the network (as -1 or +1), and pass the wanted label for every point when generating. You are done when at least 95% of the points for each request land on the requested moon and the plot shows one orange crescent and one blue one.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 46, Exercise 4: Steering the generator with a label

Each real point belongs to moon 0 (the upper crescent) or moon 1 (the lower
one). If the network is told the label while it learns to remove noise, we can
tell it which moon we want when we generate. This is conditioning in miniature:
a text prompt steers an image generator in the same way.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.neural_network import MLPRegressor

rng = np.random.default_rng(0)

data, moon = make_moons(n_samples=2000, noise=0.05, random_state=0)   # moon: 0 or 1
data = (data - data.mean(axis=0)) / data.std(axis=0)

T = 100
betas = np.geomspace(0.0005, 0.3, T)
kept = np.cumprod(1 - betas)


def add_noise(points, t):
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise


def features(points, t, label):
    """The network's input: noisy point, step (0..1), and the label as -1 or +1."""
    return np.column_stack([points, np.asarray(t) / T, 2 * np.asarray(label) - 1])


net = MLPRegressor(hidden_layer_sizes=(48, 48), batch_size=100,
                   learning_rate_init=0.01, random_state=0)
for epoch in range(160):
    t = rng.integers(0, T, size=len(data))
    noisy, noise = add_noise(data, t)
    net.partial_fit(features(noisy, t, moon), noise)      # the label goes in with the point


def generate(wanted, n=300):
    """Run the reverse process, telling the network which moon we want."""
    x = rng.standard_normal((n, 2))
    for t in range(T - 1, -1, -1):
        predicted = net.predict(features(x, np.full(n, t), np.full(n, wanted)))
        x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted) / np.sqrt(1 - betas[t])
        if t > 0:
            variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
            x = x + np.sqrt(variance) * rng.standard_normal((n, 2))
    return x


plt.figure(figsize=(5, 4))
plt.scatter(data[:, 0], data[:, 1], s=3, color="lightgray")
for wanted, colour in [(0, "tab:orange"), (1, "tab:blue")]:
    points = generate(wanted)
    # Which moon does each generated point land on? Ask its nearest real point.
    landed_on = moon[pairwise_distances(points, data).argmin(axis=1)]
    print(f"Asked for moon {wanted}: {np.mean(landed_on == wanted):.0%} of the "
          f"generated points landed on moon {wanted}")
    plt.scatter(points[:, 0], points[:, 1], s=3, color=colour, label=f"asked for moon {wanted}")
plt.legend(markerscale=4, fontsize=8)
plt.title("One network, two requests")
plt.show()
```

Expected output:

```text
Asked for moon 0: 100% of the generated points landed on moon 0
Asked for moon 1: 100% of the generated points landed on moon 1
```

One extra input column was enough. During training the network saw each noisy point together with the moon it came from, so it learned two different ways to remove noise: towards the upper crescent when the label is -1, towards the lower when it is +1. At generation time the starting noise is the same kind of round cloud for both requests, and the label alone decides where it ends up.

This is conditioning in miniature. In a text-to-image system the single number is replaced by the vectors of an encoded prompt, and the two moons by everything a caption can describe, but the principle is the one you just implemented: the description is an input to the denoiser at every step. The measurement matters too: "it landed on the requested moon" is a tiny version of checking whether a generated image actually follows its prompt.

</details>
