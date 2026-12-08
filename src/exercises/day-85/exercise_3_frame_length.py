"""
Lesson 85, Exercise 3: The frame length trade-off

A spectrogram cuts the sound into frames. Long frames separate frequencies that are
close together, and blur events that are close together in time. Short frames do
the opposite. This script builds a one-second test sound that contains both kinds
of difficulty:

    two steady tones only 40 Hz apart (1000 Hz and 1040 Hz)
    two short clicks only 20 ms apart

The script runs as it is, but spectrogram() is a stub, so the table says
"not done yet". Complete the two TODOs.
"""
import numpy as np

RATE = 8000
t = np.arange(RATE) / RATE                                     # one second

# Two steady tones only 40 Hz apart, and two short clicks only 20 ms apart.
signal = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1040 * t)
for click_time in (0.500, 0.520):
    start = int(click_time * RATE)
    signal[start:start + 8] += 6.0 * np.array([1, -1, 1, -1, 1, -1, 1, -1])   # 1 ms burst


def spectrogram(wave, size, hop):
    """(samples,) -> (frames, size // 2 + 1): energy at each frequency in each frame.

    TODO 1: write the short-time Fourier transform.
      - frame starts: np.arange(0, len(wave) - size + 1, hop)
      - cut the frames: wave[starts[:, None] + np.arange(size)]  gives (frames, size)
      - multiply every frame by np.hanning(size)
      - np.fft.rfft(frames, axis=1), then np.abs(...) ** 2
    """
    return None


def count_peaks(profile):
    """How many separate bumps does a curve have? (local maxima above half the largest value)"""
    p = np.concatenate([[0.0], profile, [0.0]])
    is_peak = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > 0.5 * p.max())
    return int(is_peak.sum())


print("frame   frame length   frequency step   tones seen   clicks seen")
for size in (64, 256, 1024):
    spec = spectrogram(signal, size, hop=size // 4)
    freqs = np.fft.rfftfreq(size, 1 / RATE)
    if spec is None:
        print(f"{size:>5} {1000 * size / RATE:>11.0f} ms {RATE / size:>13.1f} Hz      (not done yet)")
        continue
    # TODO 2: count the bumps with count_peaks.
    #   tones:  the average spectrum over time, spec.mean(axis=0), restricted to the
    #           frequencies from 800 to 1300 Hz. One bump or two?
    #   clicks: the energy above 3000 Hz in each frame, spec[:, freqs >= 3000].sum(axis=1).
    #           Only the clicks have energy up there. One bump or two?
    tones, clicks = 0, 0
    print(f"{size:>5} {1000 * size / RATE:>11.0f} ms {RATE / size:>13.1f} Hz {tones:>10} {clicks:>12}")
