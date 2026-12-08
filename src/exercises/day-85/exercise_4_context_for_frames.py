"""
Lesson 85, Exercise 4: Give the frame labeller some context

In the lesson, the recogniser that labels every frame and then merges repeats fell
apart in noise: 0.533 at noise 0.6. The reason is that it must get EVERY frame
right, and it judges each frame alone. One noisy frame in the middle of a letter
adds a letter that was never spoken.

A real acoustic model looks at many frames at once. The cheapest version of that
idea: before labelling, replace each frame's features by the average of itself and
its neighbours. Noise averages out. So do short silences, which is the price.

The script runs as it is, but add_context() returns the features unchanged, so the
three columns are identical. Complete the TODO.
"""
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
    """Average every frame with its k neighbours on each side. (frames, 20) -> (frames, 20).

    TODO: for frame i, take the mean over axis 0 of features[max(0, i - k): i + k + 1]
    (the slice stops by itself at the end of the utterance), and stack the results with
    np.stack so that the output has the same shape as the input. With k = 0, return the
    features unchanged.
    """
    return features                                   # placeholder: no context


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
