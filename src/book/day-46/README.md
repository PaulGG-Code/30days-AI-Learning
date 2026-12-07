
# Lesson 46: How image and audio generators work: diffusion and multimodal models

## A sculptor who works in fog

Our explorer has spent three lessons building systems around language models. Tonight, at camp, someone types a sentence into a phone and a picture appears: a mountain hut at dawn that no camera ever saw. No language model wrote that picture word by word. Most image generators, and many audio and video generators, are built on a different idea, called **diffusion**.

The idea sounds backwards at first. To teach a model to create pictures, we teach it to clean up ruined ones. Take real data and destroy it gradually by adding random noise. Train a network to undo one small step of that damage. Then hand the network pure noise, which contains no picture at all, and let it "repair" its way, step by step, to something that looks like the data it was trained on. It is like a sculptor who starts with a block of fog and removes whatever does not look like a statue.

This lesson builds a complete diffusion model small enough to run in your browser and to check with numbers. The data are not images but 2,000 points on a page, arranged in two crescent moons. A point has two coordinates where an image has millions of pixel values, and that is the only difference that matters: every stage of the method is here, and every stage can be plotted. The second half of the lesson explains, in prose, how the same recipe scales to images, how text steers it, and what multimodal models do.

## The forward process: destroying data on a schedule

The **forward process** adds a little Gaussian noise (random numbers from the bell curve) to every data point, again and again. After enough steps nothing of the original shape is left. Nothing is learned in this half. It is a fixed recipe.

A **noise schedule** says how much noise each step adds. Ours has 100 steps, starting tiny and growing:

```python
T = 100                                   # number of noising steps
# betas[t] = how much noise step t adds. Tiny at first, larger later.
betas = np.geomspace(0.0005, 0.3, T)
# kept[t] = share of the original signal (as variance) left after steps 0..t.
kept = np.cumprod(1 - betas)
```

Adding Gaussian noise 100 times in a row has a convenient property: the result can be computed in one jump. To get a point as it would look at step `t`, shrink the original a little and add a single dose of noise of the right size:

```python
def add_noise(points, t):
    """Jump straight to step t: shrink the points and add Gaussian noise.

    Returns the noisy points and the noise that was used (the training target).
    """
    noise = rng.standard_normal(points.shape)
    k = kept[t].reshape(-1, 1)            # works for one t or one t per point
    return np.sqrt(k) * points + np.sqrt(1 - k) * noise, noise
```

In words: `noisy = sqrt(kept) * original + sqrt(1 - kept) * noise`. The two weights are chosen so that the overall spread of the points stays the same while the mixture shifts from all signal to all noise.

```text
1. FORWARD: how much of the original picture survives
   step   signal kept   noise level
      1          1.00          0.02
     25          0.99          0.17
     50          0.91          0.41
     75          0.62          0.79
    100          0.07          1.00
   After step 100 the points have mean -0.02 and standard deviation 1.00:
   indistinguishable from plain Gaussian noise. The moons are gone.
```

The example's first figure shows the same thing in five panels: two sharp crescents, then fuzzy ones, then a shapeless round cloud. That final cloud is important. It is a distribution we know how to sample from without any model: just draw random numbers. The whole game is to learn the way back.

## Training: learning to predict the noise

The function `add_noise` returns two things: the noisy point and the noise that was mixed in. That pair is a training example for ordinary supervised learning (Day 3). The input is the noisy point together with the step number. The label is the noise. The model is a small neural network (Day 6) doing regression, trained by gradient descent to make its predicted noise close to the real noise.

```python
def features(points, t):
    """What the network sees: the noisy point (x, y) and the step, scaled to 0..1."""
    return np.column_stack([points, np.asarray(t) / T])
```

```python
for epoch in range(1, EPOCHS + 1):
    t = rng.integers(0, T, size=len(data))             # a random step for every point
    noisy, noise = add_noise(data, t)                  # fresh noise every epoch
    net.partial_fit(features(noisy, t), noise)         # one pass of gradient descent
```

Three details of this loop are the heart of diffusion training, at any scale:

*   **A random step for every example.** One network handles all 100 noise levels, so it must be told which level it is looking at. That is why `t` is an input.
*   **Fresh noise every time.** The same data point is seen with different noise at different steps in every epoch, so there is an endless supply of training examples from a fixed dataset.
*   **No labels from people.** The data supply their own supervision. Nobody had to annotate anything.

Why predict the noise, and why in small steps? Because "what noise was added to this slightly blurred point?" is a question with a reasonable answer, and a network can learn it. "Turn this pure noise into a finished picture in one go" is not: a single noisy input is compatible with countless finished pictures, and the best single guess is their blurry average. Many small steps turn one impossible problem into many easy ones.

```text
2. TRAINING: mean squared error of the predicted noise on a fixed quiz
   (always answering 'no noise' would score about 1.00)
   after epoch   1: 0.68
   after epoch  10: 0.60
   after epoch  50: 0.54
   after epoch 160: 0.52
```

The error falls and then levels off far above zero. That is expected, not a failure. At late steps a point is almost entirely noise, so the noise is easy to read off. At early steps the noise is a tiny nudge that could have come from any direction, and no model can guess it exactly. A perfect noise predictor would still score well above zero on this quiz. So the training error cannot tell us whether the model is good enough to generate. For that we have to generate.

## The reverse process: from noise to data

Generation starts from points drawn from plain Gaussian noise and walks the schedule backwards. At each step the network looks at the current points, predicts the noise in them, and we remove that step's share of it.

```python
N = 500
x = rng.standard_normal((N, 2))                        # start: nothing but noise
snapshots = {T: x.copy()}
for t in range(T - 1, -1, -1):                         # t = 99, 98, ..., 0
    predicted_noise = net.predict(features(x, np.full(N, t)))
    # Remove this step's share of the predicted noise and undo the shrinking.
    x = (x - betas[t] / np.sqrt(1 - kept[t]) * predicted_noise) / np.sqrt(1 - betas[t])
    if t > 0:
        # Put a little fresh noise back in (less than was removed), as the
        # method prescribes; the last step adds none.
        variance = betas[t] * (1 - kept[t - 1]) / (1 - kept[t])
        x = x + np.sqrt(variance) * rng.standard_normal((N, 2))
```

The update line comes from the forward formula: given the noise the network believes is in a point, it computes where that point most plausibly was one step earlier. The surprising part is the `if`: after removing noise we add a smaller amount of new noise back. This keeps the process a random walk towards the data instead of a march to the single most likely spot, and it is one reason that two runs from different starting noise give different results. The randomness of the starting noise is where the variety of a generator comes from, which is why image tools let you fix a "seed" to get the same picture again.

The second figure shows 500 points at five moments: a round cloud, a cloud that has begun to stretch, a blurred S-shape, two fuzzy arcs, and finally two crescents lying on top of the real data.

### Checking the result with numbers

A picture can flatter, so the example measures. For every generated point it finds the distance to the nearest real training point, and compares the average with two references: fresh real points drawn from the same two moons, and pure noise.

```python
def mean_gap(points, targets):
    """Average distance from each point to its nearest neighbour in targets."""
    return pairwise_distances(points, targets).min(axis=1).mean()
```

```text
3. CHECK: average distance to the nearest real training point
   fresh real points   0.021   (the best we could hope for)
   generated points    0.033
   pure noise          0.244   (what we started from)
   generated points more than 0.15 from any real point: 4.2%
   Coverage, the other way round: distance from each real point to the
   nearest generated point 0.047, to the nearest fresh real point 0.038
```

Read this honestly. The generated points are about seven times closer to the data than the noise they started as, and close to the standard set by real points, but not equal to it: 0.033 against 0.021, and about 4 in 100 generated points are strays that sit visibly off the moons. The last two lines check the opposite direction, called **coverage**: is every part of the real data represented among the generated points? Here it nearly is (0.047 against 0.038). A generator that produced only one of the two moons would pass the first test and fail this one. This small network, trained for a couple of seconds, is a working diffusion model and a slightly blurry one. Training longer or using a larger network narrows the gap.

## From points to pictures

An image is a point too, in a space with one coordinate per pixel value. A small colour image of 256 by 256 pixels is a point with 196,608 coordinates. The recipe does not change: add noise on a schedule, train a network to predict the noise, generate by starting from noise and denoising. What changes is the size of everything.

*   **The network.** Our denoiser has a few thousand weights. An image denoiser is a deep network with a very large number of weights, built from convolutional layers, attention layers (Day 12), or both, so that it can use the structure of an image: nearby pixels are related, and distant parts must agree.
*   **Working in a compressed space.** Denoising every pixel at full resolution is expensive. Many systems first train a separate network, an autoencoder (Day 4), that compresses an image into a much smaller grid of numbers called a **latent** and can decompress it again. Diffusion then happens entirely on latents, and the decoder turns the final latent into pixels. This is known as **latent diffusion**.
*   **The cost.** Each generated image needs the big network to run once per denoising step. Much engineering goes into samplers that need fewer steps.

## How text steers the picture

Our model generates "some point on the moons". A useful generator must produce what was asked for. The mechanism is **conditioning**: the denoiser receives an extra input describing what the result should be, at every step, during training and during generation.

For text-to-image, the prompt is first turned into vectors by a text encoder, a language model of the kind met on Days 11 to 16. The denoiser is trained on images paired with captions, and reads the caption's vectors (usually through attention) while predicting the noise. It learns that the right way to denoise depends on the caption: the same fuzzy blob should become a dog under one caption and a loaf of bread under another. Exercise 4 does exactly this in miniature, with a label saying which moon is wanted.

In practice the pull of the prompt is strengthened by a technique called **guidance**. At each step the model makes two noise predictions, one with the prompt and one without, and the sampler pushes further in the direction in which they differ. A guidance setting controls how hard it pushes. Low values give varied images that may ignore parts of the prompt. High values follow the prompt more closely at the cost of variety, and when pushed too far produce harsh, unnatural-looking images.

## Audio, video and models that read images

**Audio and video.** Sound can be written as a long list of numbers (the waveform) or as a picture of which frequencies are present over time, and either can be compressed into latents. Diffusion is then applied in the same way, conditioned on text, on a melody, or on a voice. Video adds time: the model must denoise many frames together so that objects stay consistent from one frame to the next, which is much of what makes video hard and costly. Diffusion is not the only approach. Another family of generators converts images or audio into sequences of discrete tokens and predicts them one after another, as a language model does with words.

**Multimodal models.** A separate development is the language model that accepts images as input. Day 24 named the trend; the mechanism is short to state. An image encoder cuts the picture into a grid of small patches and turns each patch into a vector, in the same space as the vectors that represent text tokens. To the language model these patch vectors are a run of extra, token-like items in its input, and attention relates them to the words of the question. That is how one model can answer "what does the sign in this photo say?". Reading images and generating them are different jobs, and a product may combine a model that reads with a separate model that generates.

## Limits and responsibilities

*   **Artefacts.** A diffusion model produces what is statistically plausible, not what is physically or logically checked. Typical weak spots have been fine structure that must be exactly right: hands, lettering, counts of objects, reflections, and consistency across video frames. Our 4% of stray points are the two-dimensional version of the same thing.
*   **Not for exactness.** A generator is the wrong tool for a chart of real figures, a map, or a diagram that must be correct. Use code for those. A generated image is not a record of anything that happened.
*   **Training data and consent.** These models learn from very large collections of images, audio and video made by people, often gathered without asking the creators. Whether and how that is permitted is disputed, and the rules differ by country and are still changing. A generator can also imitate a living artist's style or a real person's face or voice, which raises questions of consent whatever the law says.
*   **Memorisation.** A model can reproduce training examples closely, especially ones that appeared many times. In the toy, you would check for this by looking for generated points that sit suspiciously on top of training points.
*   **Provenance.** Two general approaches help people tell what is generated: invisible watermarks embedded in the output, and signed metadata that records how a file was made. Both help when present, and both can be lost or removed, so the absence of a mark proves nothing.

## Common mistakes

*   **Judging by the training loss.** As we saw, the loss levels off well above zero even for a good model. Judge by samples, with a measurement.
*   **Checking fidelity and not coverage.** "The outputs look real" is half a test. Also ask whether the full variety of the data appears.
*   **Forgetting to tell the network the step.** A denoiser that does not know the noise level cannot know how much to remove.
*   **A schedule that stops too early.** If real signal is left at the last step, generation starts from pure noise that the network never saw in training. (Ours keeps a small trace, 0.07, which is one source of its imperfection.)
*   **Believing the picture.** The most common mistake with generators is made by the viewer.

## Where this leads

Our explorer has now watched a shape emerge from noise and knows that nothing mystical happened: a regression model, a schedule, and a loop. The same three parts, scaled up enormously and steered by text, are what turned a typed sentence into that picture of a hut at dawn. In the exercises you will write the sampling loop yourself and then steer it. From here the remaining deep-dive lessons take up other paths the core route only pointed at.

---

*"To learn to create, the apprentice first learned to repair, one small step at a time."*

**End of Lesson 46**

---
