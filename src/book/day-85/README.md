
# Lesson 85: Sound and speech: spectrograms, recognition and synthesis

## A voice across the valley

Our explorer stands on one ridge and a guide calls from the next. What crosses the valley is not words. It is air, pushed a little closer together and a little further apart, thousands of times a second. The words are something the listener works out afterwards.

A machine that listens has the same job, and a machine that speaks has it in reverse. This lesson follows sound from the air to a list of numbers, from the numbers to a picture of frequencies over time, and from that picture to text and back. All the sound in it is made in the example file from sine waves and random noise, so every result can be checked against what we put in. At the end we will have a toy recogniser for a five-letter language of tones, and a clear view of the one difficulty that shaped real speech recognition.

## Sound is a list of numbers

A microphone measures air pressure, and a computer writes the measurement down at regular intervals. Each measurement is a **sample**. The number of samples per second is the **sampling rate**. The whole list is the **waveform**.

The simplest sound is a pure tone: pressure rising and falling as a sine wave. Its **frequency** is how many times it repeats per second, measured in hertz (Hz), and we hear frequency as pitch.

```python
RATE = 8000                      # samples per second
SIZE, HOP = 256, 128             # frame length and step, in samples (32 ms and 16 ms)


def tone(freq, seconds, rate=RATE):
    t = np.arange(int(seconds * rate)) / rate
    return np.sin(2 * np.pi * freq * t)
```

Our rate of 8,000 samples per second is that of a telephone line. Speech systems commonly use 16,000 and music uses more. Half a second of sound is already 4,000 numbers, and nothing in those numbers looks like speech or music to the eye:

```text
A chord: 4000 samples at 8000 per second. First six: [0.    0.848 1.454 1.673 1.508 1.089]
```

## Which frequencies are present: the Fourier transform

That chord is three tones added together: 440 Hz at full strength, 660 Hz at 0.6 and 1,000 Hz at 0.3. Added up, they make one wiggly line. The **Fourier transform** takes the line apart again. For each frequency in turn it measures how strongly the waveform moves in step with a sine wave of that frequency, and returns one number per frequency. The result is called the **spectrum**.

```python
strength = np.abs(np.fft.rfft(chord)) / (len(chord) / 2)       # amplitude at each frequency
freqs = np.fft.rfftfreq(len(chord), 1 / RATE)                  # 0 .. 4000 Hz in steps of 2 Hz
```

```text
Fourier transform, three strongest frequencies: 440 Hz (amplitude 1.00), 660 Hz (amplitude 0.60), 1000 Hz (amplitude 0.30)
```

It recovers the three tones and their strengths exactly. Two details in the comments matter later. The frequencies it reports run from 0 to half the sampling rate, here 4,000 Hz, and no further. And they come in steps of `rate / number of samples`: 4,000 samples at 8,000 per second give steps of 2 Hz. A longer stretch of sound gives finer steps.

## Why the sampling rate must exceed twice the highest frequency

Why does the spectrum stop at half the sampling rate? Because above it, the samples cannot tell frequencies apart. To record a wave you need at least two samples per cycle, one for the rise and one for the fall. A tone that repeats faster than that slips between the samples and comes out looking like a slower one. This is **aliasing**.

```python
n = np.arange(40)
high = np.sin(2 * np.pi * 5000 * n / RATE)                     # 5000 Hz, above RATE / 2 = 4000
low = -np.sin(2 * np.pi * 3000 * n / RATE)                     # 3000 Hz, upside down
```

```text
Sampled at 8000 Hz, a 5000 Hz tone and a 3000 Hz tone give the same numbers: largest difference 2.1e-14
   a 1000 Hz tone, sampled at 8000, shows up at 1000 Hz
   a 3900 Hz tone, sampled at 8000, shows up at 3900 Hz
   a 4100 Hz tone, sampled at 8000, shows up at 3900 Hz
   a 5000 Hz tone, sampled at 8000, shows up at 3000 Hz
   a 7000 Hz tone, sampled at 8000, shows up at 1000 Hz
```

The 5,000 Hz tone and the 3,000 Hz tone are not merely similar. They produce the same list of numbers, to fourteen decimal places. Once sampled, the information that would distinguish them is gone, and no later processing can restore it. A tone at a frequency `f` between half the rate and the rate is folded back to `rate - f`.

So the rule is: the sampling rate must be more than twice the highest frequency in the sound. Since real sounds contain all sorts of high frequencies, recording equipment removes everything above half the rate with a filter before sampling. The same applies whenever you lower the rate of a recording: filter first, then drop samples. Good audio libraries do this for you. Taking every second sample by hand does not.

## The spectrogram: frequencies over time

One spectrum for a whole recording says which frequencies occurred, but not when. Speech is all about when. The fix is the **short-time Fourier transform**: cut the waveform into short overlapping **frames**, and take the Fourier transform of each one. Stack the results and you have the **spectrogram**: a grid with time along one axis and frequency along the other, where each cell says how much energy that frequency had at that moment.

```python
def spectrogram(wave):
    """(samples,) -> (frames, SIZE // 2 + 1): the energy at each frequency in each short frame."""
    starts = np.arange(0, len(wave) - SIZE + 1, HOP)
    frames = wave[starts[:, None] + np.arange(SIZE)]           # (frames, SIZE), overlapping
    frames = frames * np.hanning(SIZE)                         # fade each frame in and out
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2
```

Each frame is 256 samples (32 milliseconds), and a new frame starts every 128 samples. Multiplying by `np.hanning` fades each frame in and out. Without that, the abrupt cut at each end of a frame behaves like a click and smears energy across all frequencies.

To see it work, the example makes a tone that glides steadily from 300 Hz up to 3,000 Hz in one second:

```text
Spectrogram of a 1-second glide from 300 to 3000 Hz: 8000 samples -> (61, 129) (frames, frequencies)
   strongest frequency in frames 0, 15, 30, 45, 60: [343, 1000, 1625, 2281, 2937] Hz
```

Eight thousand samples have become a grid of 61 frames by 129 frequencies, and the strongest frequency climbs from frame to frame as it should. The example's first figure shows it as a rising diagonal line.

Two things have been given up. The frame length is a compromise: a longer frame separates frequencies that are close together, and blurs events that are close together in time. Exercise 3 measures that. And `np.abs` threw away the **phase**: where in its cycle each frequency was. The ear cares little about phase, which is why recognition can ignore it, and why turning a spectrogram back into sound needs extra work.

## The mel scale

Human hearing does not treat all frequencies equally. The step from 300 to 400 Hz is easy to hear. The step from 3,300 to 3,400 Hz is barely noticeable. The **mel scale** is a way of spacing frequencies so that equal steps sound about equally large: nearly linear at the bottom and compressed towards the top. A common formula is `mel = 2595 * log10(1 + hz / 700)`.

In practice the 129 frequency columns are summed into a smaller number of bands spaced evenly on the mel scale, and then the logarithm is taken, because loudness is also heard in ratios.

```text
20 mel bands. Centre frequencies (Hz): [  66  139  219  306  402  506  621  746  883 1033 1198 1378 1575 1791
 2028 2287 2570 2881 3220 3593]
```

The lowest bands are about 70 Hz apart and the highest nearly 400. The result is the **log-mel spectrogram**, and it is the usual input of a speech model: a few dozen numbers per frame (80 is a common choice), with a new frame every hundredth of a second or so. It has the same shape as the image of lesson 83: a grid of numbers. One axis of this grid is time.

## Speech recognition is a sequence problem

**Speech recognition** takes a sequence of frames and produces a sequence of characters or tokens. What makes it hard is that the two sequences have different lengths and nobody says which frames belong to which character. A vowel may last three frames in one utterance and thirty in the next. This is the **alignment** problem.

Our toy language makes it concrete. It has five letters, each a tone: `a` is 500 Hz, `e` 800, `i` 1,200, `o` 1,700 and `u` 2,400. A word is three letters. When a word is "spoken", each letter lasts anywhere from 60 to 180 milliseconds, at a pitch a few percent off, at a random loudness, with short silences between letters and noise over everything. Here is the word `eeo`, with each frame labelled by the letter it sounds most like (`-` means no letter):

```text
One utterance of 'eeo': 4936 samples -> 37 frames
   frame labels: --eeeeeeeeeeee---eeeeeee--ooooooooo--
   merge repeats, drop blanks: 'eeo'      whole-word template says: 'eeo'
```

Thirty-seven frames, three letters. The first `e` took twelve frames and the second took seven. The rule that turns the frame labels into text is short:

```python
def collapse(symbols):
    """The CTC decoding rule: merge repeated symbols, then drop the blanks."""
    merged = [s for i, s in enumerate(symbols) if i == 0 or s != symbols[i - 1]]
    return "".join(s for s in merged if s != "-")
```

Notice what the blank is for. Without the `-` frames between them, the two `e` sounds would merge into one and the word would come out as `eo`.

## Two toy recognisers, and what noise does to them

The example recognises words in two ways. Both use the simplest classifier there is: average the training examples of each class into a **template**, and assign a new example to the nearest template.

*   **Whole-word templates.** Stretch or squeeze each utterance's log-mel spectrogram to exactly 12 frames, flatten it, and compare with one template per word.
*   **Frame labels and collapse.** Compare each frame with one template per letter (and one for the blank), then apply `collapse`.

```text
Accuracy on 240 new utterances per noise level (tone amplitude is 0.6 to 1.0):
   noise    whole-word templates    frame labels + collapse
    0.1              1.000                    1.000
    0.3              1.000                    1.000
    0.6              1.000                    0.533
    1.0              1.000                    0.042
    2.0              0.921                    0.000
    3.0              0.617                    0.000
Four words never heard in training (noise 0.3): whole-word templates 0.000, frame labels + collapse 1.000
```

The whole-word method is sturdy. Even when the noise is as strong as the tones it makes no mistakes, because one wrong frame hardly moves a vector built from the whole utterance. But look at the last line. Given four words it has no template for, it scores zero. It can only ever answer with one of the six words it knows. A recogniser for a real language would need a template for every word, and still could not write a name it had never heard.

The frame method spells. It gets all four new words right, because they are made of letters it knows. Its weakness is the other column: it falls apart as noise grows, because it must get every one of some forty frames right, and it judges each frame alone. One noisy frame in the middle of an `e` and the output gains a letter that was never spoken. Exercise 4 gives it a little context and measures the gain.

Be clear about how much the toy leaves out. Real speech sounds are not single tones, they change with their neighbours, and they differ from speaker to speaker. And we cheated in training: the frame templates were built from frames labelled with their letter, which we knew because we synthesised the audio. For real recordings nobody has that. The data is audio with a transcript, and no timings.

## How real recognisers handle alignment

Two published families of method solve the alignment problem without frame labels.

**CTC** (connectionist temporal classification) keeps our picture. A neural network reads the frames and, for each one, gives a probability for every character and for the blank. The collapse rule is exactly the one above. The idea is in the training. Many different frame labellings collapse to the same text: `-ee-eo`, `e-eeo-`, and so on. CTC adds up the probability of all of them, which a dynamic-programming calculation does efficiently, and trains the network to make that total large for the correct transcript. The network is never told which alignment is right. It finds one that works. Because the label of each frame is chosen independently of the labels of the other frames, CTC systems often add a language model to choose between spellings that sound alike.

**Encoder-decoder** models let attention do the alignment. An encoder, usually a transformer, reads the log-mel frames, often after a few layers that shorten the sequence. A decoder then writes the text one token at a time, exactly as a language model does, while attending to the encoder's output (the cross-attention mentioned in lesson 63). Which frames it looks at for each token is learned, not prescribed. The decoder is a language model, so its output is fluent. That is also its typical failure: on silence, noise or unclear speech it can write fluent text that nobody said.

The same recipe as lesson 83 puts speech into a language model: an audio encoder turns the frames into vectors, a small projector maps them to the model's width, and they take their place in the sequence beside the text tokens.

## From text back to sound

**Speech synthesis** runs the other way, and has classically had two stages. First a model turns text into a log-mel spectrogram, deciding how long each sound lasts and how the pitch moves. Then a second model, called a **vocoder**, turns the spectrogram into a waveform. The vocoder is needed because of the phase we threw away: it has to invent thousands of samples per second that are consistent with the picture and sound natural. One sentence can be spoken in many correct ways, so synthesis is a generation problem like those of lesson 46, and diffusion is one of the tools used for it.

A newer route makes sound look like text. A **neural audio codec** is a pair of networks trained together: an encoder compresses a waveform into a short sequence of whole numbers taken from a learned codebook, and a decoder rebuilds the waveform from them. Each second of sound becomes some tens of frames, each described by a few code numbers. Those numbers are **audio tokens**. A language model can be trained to predict them like any other tokens, and the codec's decoder turns its predictions into sound. A model that reads and writes audio tokens can listen and speak without passing through text, and so can carry tone of voice, which a transcript loses. Lesson 86 builds the central part, the learned codebook, on images.

## Common mistakes, and how to know it works

*   **A mismatch in sampling rate.** A model trained on 16,000 samples per second, given 8,000 or 44,100 without conversion, hears everything at the wrong pitch and speed. It is the most common bug in audio code and it raises no error.
*   **Lowering the sampling rate without filtering.** The aliasing table above is what happens.
*   **Features that differ between training and use.** Frame length, step, number of mel bands, and whether and how the logarithm is taken must match exactly.
*   **Training on clean sound and deploying in noise.** Our frame recogniser was trained at noise 0.3 and fell to 0.533 at noise 0.6. Real systems train on varied and deliberately degraded audio.
*   **Trusting a fluent transcript.** Check what a recogniser writes for silence and for noise alone.

You know a pipeline is right when a tone of known frequency appears in the right row of the spectrogram, when the frame count equals what the step size predicts, and when the error rate is measured on recordings like those the system will meet: the same microphones, accents and background noise. The usual measure is the word error rate: the number of word substitutions, deletions and insertions, divided by the number of words actually spoken.

When not to use any of this: if the input is already text, or the task only needs to know whether there is sound at all, a spectrogram and a model are more than the job needs.

## Where this leads

Our explorer can now turn a call across the valley into a grid of numbers, read letters out of the grid, and has seen how the reverse journey is made. Three lessons have brought pictures and sound to the door of the language model in two forms: as continuous vectors passed through a projector, and as discrete tokens from a codebook. Lesson 86 puts the two side by side, builds a codebook, and looks at how one model is trained to handle all of them at once.

---

*"The valley carries only pressure; the frames, the letters and the words are what the listener builds on the far side."*

**End of Lesson 85**

---
