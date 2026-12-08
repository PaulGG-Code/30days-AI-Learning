"""
Lesson 85 Example: From a waveform to a spectrogram to a toy speech recogniser (numpy only)

Every sound in this file is synthesised here, from sine waves and random noise.

  1. a waveform is a list of numbers; the Fourier transform says which frequencies are in it
  2. aliasing: a tone above half the sampling rate is indistinguishable from a lower one
  3. the spectrogram: Fourier transforms of short overlapping frames, one after another
  4. the mel scale: frequency bands that are narrow at the bottom and wide at the top
  5. a toy recogniser. Five "letters" are five tones. A "word" is three letters spoken at
     an uneven speed, with noise. Two ways to recognise it:
       - whole-word templates: stretch the spectrogram to a fixed length, find the nearest word
       - frame by frame: label every frame with a letter or "blank", then merge repeats
         and drop blanks (the decoding rule of CTC)
"""
import numpy as np
import matplotlib.pyplot as plt

RATE = 8000                      # samples per second
SIZE, HOP = 256, 128             # frame length and step, in samples (32 ms and 16 ms)


def tone(freq, seconds, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    return np.sin(2 * np.pi * freq * t)


# --- 1. Which frequencies are present? ----------------------------------------------------
chord = tone(440, 0.5) + 0.6 * tone(660, 0.5) + 0.3 * tone(1000, 0.5)
print(f"A chord: {len(chord)} samples at {RATE} per second. First six: {np.round(chord[:6], 3)}")
strength = np.abs(np.fft.rfft(chord)) / (len(chord) / 2)       # amplitude at each frequency
freqs = np.fft.rfftfreq(len(chord), 1 / RATE)                  # 0 .. 4000 Hz in steps of 2 Hz
top = np.sort(np.argsort(-strength, kind="stable")[:3])
print("Fourier transform, three strongest frequencies:",
      ", ".join(f"{freqs[i]:.0f} Hz (amplitude {strength[i]:.2f})" for i in top))

# --- 2. Aliasing --------------------------------------------------------------------------
n = np.arange(40)
high = np.sin(2 * np.pi * 5000 * n / RATE)                     # 5000 Hz, above RATE / 2 = 4000
low = -np.sin(2 * np.pi * 3000 * n / RATE)                     # 3000 Hz, upside down
print(f"\nSampled at {RATE} Hz, a 5000 Hz tone and a 3000 Hz tone give the same numbers:"
      f" largest difference {np.abs(high - low).max():.1e}")
for f in (1000, 3900, 4100, 5000, 7000):
    spectrum = np.abs(np.fft.rfft(tone(f, 0.5)))
    print(f"   a {f} Hz tone, sampled at {RATE}, shows up at {freqs[spectrum.argmax()]:.0f} Hz")


# --- 3. The spectrogram: short-time Fourier transform ----------------------------------------
def spectrogram(wave):
    """(samples,) -> (frames, SIZE // 2 + 1): the energy at each frequency in each short frame."""
    starts = np.arange(0, len(wave) - SIZE + 1, HOP)
    frames = wave[starts[:, None] + np.arange(SIZE)]           # (frames, SIZE), overlapping
    frames = frames * np.hanning(SIZE)                         # fade each frame in and out
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


frame_freqs = np.fft.rfftfreq(SIZE, 1 / RATE)                  # 129 frequencies, 31.25 Hz apart
t = np.arange(RATE) / RATE
chirp = np.sin(2 * np.pi * (300 * t + 1350 * t ** 2))          # a tone gliding from 300 to 3000 Hz
chirp_spec = spectrogram(chirp)
print(f"\nSpectrogram of a 1-second glide from 300 to 3000 Hz: {len(chirp)} samples -> {chirp_spec.shape}"
      " (frames, frequencies)")
print("   strongest frequency in frames 0, 15, 30, 45, 60:",
      [int(frame_freqs[chirp_spec[i].argmax()]) for i in (0, 15, 30, 45, 60)], "Hz")


# --- 4. The mel scale ----------------------------------------------------------------------
def mel_filters(bands=20):
    """(bands, 129): triangular filters, equally spaced on the mel scale from 0 to RATE / 2."""
    to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    to_hz = lambda mel: 700 * (10 ** (mel / 2595) - 1)
    edges = to_hz(np.linspace(0, to_mel(RATE / 2), bands + 2))
    filters = np.zeros((bands, len(frame_freqs)))
    for b in range(bands):
        left, centre, right = edges[b], edges[b + 1], edges[b + 2]
        rising = (frame_freqs - left) / (centre - left)
        falling = (right - frame_freqs) / (right - centre)
        filters[b] = np.clip(np.minimum(rising, falling), 0, None)
    return filters, edges[1:-1]


MEL, centres = mel_filters()
print("\n20 mel bands. Centre frequencies (Hz):", np.round(centres).astype(int))


def log_mel(wave):
    """The usual input of a speech model: (frames, 20) log energies in mel bands."""
    energies = np.log(spectrogram(wave) @ MEL.T + 1e-3)
    return energies - energies.mean(axis=1, keepdims=True)      # remove each frame's overall loudness


# --- 5. A toy language: five letters, six words -----------------------------------------------
LETTERS = {"a": 500, "e": 800, "i": 1200, "o": 1700, "u": 2400}     # each letter is a tone (Hz)
WORDS = ["aio", "eua", "oie", "uai", "iou", "eeo"]                  # "eeo" repeats a letter
SYMBOLS = list(LETTERS) + ["-"]                                     # "-" is the blank: no letter


def speak(word, rng, noise):
    """Synthesise a word. Returns the waveform and, for each frame, the symbol being 'spoken'."""
    pieces, marks = [np.zeros(rng.integers(200, 600))], ["-"]       # a little silence first
    for letter in word:
        seconds = rng.uniform(0.06, 0.18)                           # uneven speed: 60 to 180 ms
        pitch = LETTERS[letter] * rng.uniform(0.97, 1.03)           # voices are not exactly in tune
        pieces += [rng.uniform(0.6, 1.0) * tone(pitch, seconds), np.zeros(rng.integers(300, 700))]
        marks += [letter, "-"]
    wave = np.concatenate(pieces)
    owner = np.repeat(marks, [len(p) for p in pieces])              # the symbol at every sample
    wave = wave + rng.normal(0, noise, len(wave))
    centre_of_frame = np.arange(0, len(wave) - SIZE + 1, HOP) + SIZE // 2
    return wave, owner[centre_of_frame]


def fixed_length(features, length=12):
    """Stretch or squeeze the time axis to exactly `length` frames, then flatten."""
    rows = np.linspace(0, len(features) - 1, length).round().astype(int)
    return features[rows].reshape(-1)


def collapse(symbols):
    """The CTC decoding rule: merge repeated symbols, then drop the blanks."""
    merged = [s for i, s in enumerate(symbols) if i == 0 or s != symbols[i - 1]]
    return "".join(s for s in merged if s != "-")


# Training material: 40 utterances of each word, with some noise.
rng = np.random.default_rng(0)
word_vectors = {w: [] for w in WORDS}
frame_vectors = {s: [] for s in SYMBOLS}
for word in WORDS:
    for _ in range(40):
        wave, frame_symbols = speak(word, rng, noise=0.3)
        features = log_mel(wave)
        word_vectors[word].append(fixed_length(features))
        for symbol in SYMBOLS:
            frame_vectors[symbol].extend(features[frame_symbols == symbol])
word_templates = np.array([np.mean(word_vectors[w], axis=0) for w in WORDS])      # (6, 240)
frame_templates = np.array([np.mean(frame_vectors[s], axis=0) for s in SYMBOLS])  # (6, 20)


def nearest(vectors, templates):
    """Index of the closest template (squared distance) for each row of vectors."""
    return ((vectors[:, None, :] - templates[None]) ** 2).sum(axis=2).argmin(axis=1)


def recognise_whole(wave):
    return WORDS[nearest(fixed_length(log_mel(wave))[None], word_templates)[0]]


def recognise_frames(wave):
    labels = [SYMBOLS[i] for i in nearest(log_mel(wave), frame_templates)]
    return collapse(labels), "".join(labels)


example, _ = speak("eeo", np.random.default_rng(1), noise=0.3)
decoded, per_frame = recognise_frames(example)
print(f"\nOne utterance of 'eeo': {len(example)} samples -> {len(per_frame)} frames")
print(f"   frame labels: {per_frame}")
print(f"   merge repeats, drop blanks: '{decoded}'      whole-word template says: '{recognise_whole(example)}'")

print("\nAccuracy on 240 new utterances per noise level (tone amplitude is 0.6 to 1.0):")
print("   noise    whole-word templates    frame labels + collapse")
levels, scores = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0), []
for noise in levels:
    test_rng = np.random.default_rng(100)
    hits = np.zeros(2)
    for word in WORDS * 40:
        wave, _ = speak(word, test_rng, noise)
        hits += [recognise_whole(wave) == word, recognise_frames(wave)[0] == word]
    scores.append(hits / 240)
    print(f"   {noise:>4.1f} {scores[-1][0]:>18.3f} {scores[-1][1]:>24.3f}")

# Words that were never in the training material. Templates exist only for the six known words.
new_words, test_rng, hits = ["uoa", "iea", "oou", "aeu"], np.random.default_rng(200), np.zeros(2)
for word in new_words * 30:
    wave_new, _ = speak(word, test_rng, noise=0.3)
    hits += [recognise_whole(wave_new) == word, recognise_frames(wave_new)[0] == word]
print(f"Four words never heard in training (noise 0.3): whole-word templates {hits[0] / 120:.3f},"
      f" frame labels + collapse {hits[1] / 120:.3f}")

# --- Figures ------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].imshow(np.log(chirp_spec.T + 1e-3), origin="lower", aspect="auto", extent=[0, 1, 0, RATE / 2])
axes[0].set(title="spectrogram of the glide", xlabel="time (s)", ylabel="frequency (Hz)")
axes[1].imshow(log_mel(example).T, origin="lower", aspect="auto")
axes[1].set(title="log-mel spectrogram of 'eeo'", xlabel="frame", ylabel="mel band")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 3.8))
plt.plot(levels, [s[0] for s in scores], "o-", label="whole-word templates")
plt.plot(levels, [s[1] for s in scores], "s-", label="frame labels + collapse")
plt.xlabel("noise (standard deviation)")
plt.ylabel("accuracy")
plt.legend()
plt.tight_layout()
plt.show()
