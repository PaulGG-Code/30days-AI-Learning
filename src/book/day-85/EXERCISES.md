These exercises practise the decisions that audio work forces early: what sampling does to a signal, which kind of recogniser fits which product, how long a frame should be, and what a little context is worth to a recogniser that labels frames.

## Exercise 1: Every second sample

A developer has speech recorded at 16,000 samples per second and a model that expects 8,000. To convert, they keep every second sample (`wave[::2]`). The recordings contain many "s" sounds, whose energy lies mostly between 5,000 and 7,000 Hz. (a) What is the highest frequency an 8,000 Hz recording can represent? (b) Where does a 6,000 Hz component of an "s" end up after this conversion? (c) Why is that worse than simply losing it, and what should the developer do? (d) The model works on log-mel frames with 80 bands and a new frame every 10 milliseconds. For a 10-second clip, compare the number of samples with the number of numbers the model receives.

<details>
<summary>Show answer</summary>

**(a)** Half the sampling rate: 4,000 Hz. Anything above that cannot be represented at 8,000 samples per second.

**(b)** Keeping every second sample is the same as sampling the original sound at 8,000 Hz with no filter in front. A component at 6,000 Hz is above the 4,000 Hz limit, so it folds back to `8000 - 6000 = 2000` Hz. The whole band from 5,000 to 7,000 Hz lands between 3,000 and 1,000 Hz, turned upside down.

**(c)** If the "s" energy were simply removed, the result would sound like a telephone: dull, but every remaining frequency would be true. Folded back, the hiss of each "s" is added on top of the range from 1,000 to 3,000 Hz, which is where much of the information that distinguishes vowels and consonants sits. The recording now contains sounds that were never made, in the band the model relies on most, and nothing downstream can take them out again, because once sampled they are indistinguishable from real energy at those frequencies. The lesson's table showed the extreme case: a 5,000 Hz tone and a 3,000 Hz tone giving identical samples.

The fix is to remove everything above 4,000 Hz first, with a low-pass filter, and only then keep every second sample. Every audio library has a resampling function that does both steps. Use it, and check the result once by converting a pure 6,000 Hz tone: the output should be near silence, not a 2,000 Hz tone.

**(d)** Ten seconds at 8,000 samples per second is 80,000 samples. A frame every 10 milliseconds gives about 1,000 frames, each with 80 numbers: 80,000 numbers. The amount is the same, and the arrangement is the gain. The model receives a sequence of 1,000 items, not 80,000, and attention costs grow with the square of the sequence length (lesson 40). Each item already says which frequencies are present, which is what distinguishes speech sounds, instead of leaving the model to discover the Fourier transform. Published recognisers usually shorten the sequence further with a few layers before the transformer.

</details>

## Exercise 2: Twenty commands in a kitchen, and a dictation app

A company is building two products. The first is a kitchen appliance that must respond to exactly twenty spoken commands ("start", "stop", "timer five minutes" and so on), on a small chip, with an extractor fan running. The second is a dictation app for doctors' letters. An engineer proposes one large encoder-decoder recogniser for both. Using what the lesson's two toy recognisers showed, say what you would build for each product, and name one specific risk of the engineer's proposal for each.

<details>
<summary>Show answer</summary>

The two toy recognisers stand for two ends of a real trade-off. The whole-word recogniser was nearly immune to noise and could only ever answer with a word it had a template for. The recogniser that spelled could write words it had never heard and broke easily.

**The appliance** is the whole-word case. The vocabulary is closed and small, the noise is heavy and known in advance, and the hardware is tiny. Build a classifier with twenty-one outputs (the twenty commands and "none of these") over a second or two of log-mel frames, and train it on recordings made with the fan running, at different distances, by many voices. The "none of these" class matters as much as the commands: most of what a kitchen microphone hears is not a command, and the appliance must not start because someone said something similar. The risk in using a general recogniser here: it will transcribe whatever it hears, including fluent text for fan noise alone, and something then has to map free text onto commands. It is also far larger than the chip allows.

**The dictation app** is the spelling case. The vocabulary is open: drug names, patient names, new terms. A fixed list of words cannot work, as the lesson's "four words never heard in training" line showed. Here a large recogniser that writes text in sub-word tokens is the right tool, either the CTC kind or the encoder-decoder kind. The risk of the encoder-decoder kind is the one the lesson named: its decoder is a language model, and on silence, a cough or a mumbled word it can write a fluent, plausible phrase that the doctor did not say. In a medical letter that is worse than a visible gap. Mitigations: detect and cut silence before recognition, measure the word error rate on real recordings from the clinics (accents, room noise, medical vocabulary) and not on a general benchmark, check drug names and doses against a list, and show the doctor the text to confirm.

In both cases the decision came from the same three questions: is the vocabulary closed or open, what is the noise, and what does a wrong output cost.

</details>

## Exercise 3: The frame length trade-off

Open the "Run it" tab and pick `exercise_3_frame_length.py` from the file list. It builds a one-second test sound with two steady tones only 40 Hz apart and two short clicks only 20 milliseconds apart. First write the `spectrogram` function yourself (the TODO lists the four steps). Then, for frame lengths of 64, 256 and 1,024 samples, use `count_peaks` to count how many separate tones the spectrogram shows along the frequency axis and how many separate clicks along the time axis. You are done when the table has numbers in both columns. Is there a frame length that sees two tones and two clicks?

<details>
<summary>Show answer</summary>

```python
import numpy as np

RATE = 8000
t = np.arange(RATE) / RATE                                     # one second

# Two steady tones only 40 Hz apart, and two short clicks only 20 ms apart.
signal = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1040 * t)
for click_time in (0.500, 0.520):
    start = int(click_time * RATE)
    signal[start:start + 8] += 6.0 * np.array([1, -1, 1, -1, 1, -1, 1, -1])   # 1 ms burst


def spectrogram(wave, size, hop):
    """(samples,) -> (frames, size // 2 + 1): energy at each frequency in each frame."""
    starts = np.arange(0, len(wave) - size + 1, hop)
    frames = wave[starts[:, None] + np.arange(size)] * np.hanning(size)
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


def count_peaks(profile):
    """How many separate bumps does a curve have? (local maxima above half the largest value)"""
    p = np.concatenate([[0.0], profile, [0.0]])
    is_peak = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > 0.5 * p.max())
    return int(is_peak.sum())


print("frame   frame length   frequency step   tones seen   clicks seen")
for size in (64, 256, 1024):
    spec = spectrogram(signal, size, hop=size // 4)
    freqs = np.fft.rfftfreq(size, 1 / RATE)
    # Along frequency: the average spectrum between 800 and 1300 Hz. One bump or two?
    tones = count_peaks(spec.mean(axis=0)[(freqs >= 800) & (freqs <= 1300)])
    # Along time: the energy above 3000 Hz, where only the clicks live. One bump or two?
    clicks = count_peaks(spec[:, freqs >= 3000].sum(axis=1))
    print(f"{size:>5} {1000 * size / RATE:>11.0f} ms {RATE / size:>13.1f} Hz {tones:>10} {clicks:>12}")
```

```text
frame   frame length   frequency step   tones seen   clicks seen
   64           8 ms         125.0 Hz          1            2
  256          32 ms          31.2 Hz          1            2
 1024         128 ms           7.8 Hz          2            1
```

No frame length sees both. With 64 or 256 samples per frame the clicks are separate and the two tones are one bump. With 1,024 the tones are separate and the two clicks are one.

The middle column says why for the tones. The Fourier transform of a frame reports frequencies in steps of `rate / frame length`. At 125 Hz or 31 Hz per step, two tones 40 Hz apart fall into the same or neighbouring steps and merge (the fade-in and fade-out of each frame widens every peak a little more). At 7.8 Hz per step there are five steps between them. For the clicks it is the frame's duration that counts: a 128-millisecond frame contains both clicks at once and cannot say they were 20 milliseconds apart.

This is not a weakness of the code. A frequency is a statement about repetition over time, so measuring it precisely requires watching for a long time, and watching for a long time means not knowing when things happened. Every spectrogram chooses a point on that trade-off. Speech systems usually choose frames of about 25 milliseconds with a new frame every 10: short enough to follow the fastest speech sounds, long enough to separate the frequency bands that distinguish them.

</details>

## Exercise 4: Give the frame labeller some context

Open the "Run it" tab and pick `exercise_4_context_for_frames.py` from the file list. It contains the lesson's toy language and the recogniser that labels every frame and then merges repeats, which scored 0.533 at noise 0.6. Complete `add_context` so that, before labelling, each frame's features are replaced by the average of itself and its `k` neighbours on each side. You are done when the three columns of the table differ. What does context buy at noise 0.6, what does it cost at noise 0.1, and what does the last column show?

<details>
<summary>Show answer</summary>

```python
import numpy as np

RATE, SIZE, HOP = 8000, 256, 128


# --- The lesson's features: log-mel spectrogram, 20 bands ----------------------------------
def spectrogram(wave):
    starts = np.arange(0, len(wave) - SIZE + 1, HOP)
    frames = wave[starts[:, None] + np.arange(SIZE)] * np.hanning(SIZE)
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


def mel_filters(bands=20):
    frame_freqs = np.fft.rfftfreq(SIZE, 1 / RATE)
    to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
    edges = to_hz(np.linspace(0, to_mel(RATE / 2), bands + 2))
    filters = np.zeros((bands, len(frame_freqs)))
    for b in range(bands):
        rising = (frame_freqs - edges[b]) / (edges[b + 1] - edges[b])
        falling = (edges[b + 2] - frame_freqs) / (edges[b + 2] - edges[b + 1])
        filters[b] = np.clip(np.minimum(rising, falling), 0, None)
    return filters


MEL = mel_filters()


def log_mel(wave):
    energies = np.log(spectrogram(wave) @ MEL.T + 1e-3)
    return energies - energies.mean(axis=1, keepdims=True)


# --- The lesson's toy language ---------------------------------------------------------------
LETTERS = {"a": 500, "e": 800, "i": 1200, "o": 1700, "u": 2400}
WORDS = ["aio", "eua", "oie", "uai", "iou", "eeo"]
SYMBOLS = list(LETTERS) + ["-"]


def speak(word, rng, noise):
    pieces, marks = [np.zeros(rng.integers(200, 600))], ["-"]
    for letter in word:
        seconds = rng.uniform(0.06, 0.18)
        pitch = LETTERS[letter] * rng.uniform(0.97, 1.03)
        t = np.arange(int(seconds * RATE)) / RATE
        pieces += [rng.uniform(0.6, 1.0) * np.sin(2 * np.pi * pitch * t), np.zeros(rng.integers(300, 700))]
        marks += [letter, "-"]
    wave = np.concatenate(pieces)
    owner = np.repeat(marks, [len(p) for p in pieces])
    wave = wave + rng.normal(0, noise, len(wave))
    return wave, owner[np.arange(0, len(wave) - SIZE + 1, HOP) + SIZE // 2]


def collapse(symbols):
    merged = [s for i, s in enumerate(symbols) if i == 0 or s != symbols[i - 1]]
    return "".join(s for s in merged if s != "-")


# One template per symbol (five letters and the blank), from 240 training utterances.
rng = np.random.default_rng(0)
frame_vectors = {s: [] for s in SYMBOLS}
for word in WORDS:
    for _ in range(40):
        wave, frame_symbols = speak(word, rng, noise=0.3)
        features = log_mel(wave)
        for symbol in SYMBOLS:
            frame_vectors[symbol].extend(features[frame_symbols == symbol])
frame_templates = np.array([np.mean(frame_vectors[s], axis=0) for s in SYMBOLS])


def label_frames(features):
    """Nearest template for every frame -> a string such as '--eeee--oo-'."""
    distances = ((features[:, None, :] - frame_templates[None]) ** 2).sum(axis=2)
    return "".join(SYMBOLS[i] for i in distances.argmin(axis=1))


def add_context(features, k):
    """Average every frame with its k neighbours on each side. (frames, 20) -> (frames, 20)."""
    if k == 0:
        return features
    return np.stack([features[max(0, i - k): i + k + 1].mean(axis=0) for i in range(len(features))])


CONTEXTS = (0, 1, 2)
print("accuracy on 240 new utterances, by number of neighbouring frames averaged in on each side")
print("   noise      k = 0      k = 1      k = 2")
for noise in (0.1, 0.3, 0.6, 1.0):
    test_rng = np.random.default_rng(100)
    hits = np.zeros(len(CONTEXTS))
    lost_double = np.zeros(len(CONTEXTS))
    for word in WORDS * 40:
        wave, _ = speak(word, test_rng, noise)
        features = log_mel(wave)
        decoded = [collapse(label_frames(add_context(features, k))) for k in CONTEXTS]
        hits += [d == word for d in decoded]
        lost_double += [word == "eeo" and d == "eo" for d in decoded]
    print(f"   {noise:>4.1f} {hits[0] / 240:>10.3f} {hits[1] / 240:>10.3f} {hits[2] / 240:>10.3f}"
          f"      'eeo' heard as 'eo': {lost_double.astype(int)} of 40")
```

```text
accuracy on 240 new utterances, by number of neighbouring frames averaged in on each side
   noise      k = 0      k = 1      k = 2
    0.1      1.000      0.983      0.908      'eeo' heard as 'eo': [ 0  4 22] of 40
    0.3      1.000      1.000      0.963      'eeo' heard as 'eo': [0 0 9] of 40
    0.6      0.533      0.875      0.858      'eeo' heard as 'eo': [0 0 4] of 40
    1.0      0.042      0.017      0.008      'eeo' heard as 'eo': [4 2 0] of 40
```

At noise 0.6, one neighbour on each side lifts the accuracy from 0.533 to 0.875. Noise is different in every frame and the tone is the same, so averaging three frames keeps the tone and shrinks the noise, and far fewer frames get a wrong label in the middle of a letter.

At noise 0.1 the same averaging costs accuracy: 1.000 falls to 0.983 with `k = 1` and to 0.908 with `k = 2`. The last column shows where the errors come from. The word `eeo` depends on the short silence between its two `e` sounds. Averaging over five frames (`k = 2`) smears the two tones across that silence, the blank frames between them disappear, the repeats merge, and the word is heard as `eo`: 22 of 40 times at the lowest noise. The averaging removes whatever is short, whether it is noise or signal.

At noise 1.0 nothing helps. Averaging three or five frames is not enough context for sound that is mostly noise.

A real acoustic model does not use a fixed average. It is a network that sees a wide stretch of frames and learns from data what to do with them: when a dip is a real silence between two identical sounds and when it is a flaw to be smoothed over. The exercise shows both why context is needed and why it has to be learned.

</details>
