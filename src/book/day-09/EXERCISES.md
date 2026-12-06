These exercises practise deciding when order matters, reasoning about fading gradients, and running a recurrent network by hand.

## Exercise 1: Does this task need memory?

For each task, decide whether the order of the inputs matters (so a sequence model such as an RNN or LSTM is a sensible choice) or not. For the ones where order matters, say whether you need one output for the whole sequence (`return_sequences=False` in the last recurrent layer) or one output per time step (`return_sequences=True`).

1. Deciding whether a film review is positive or negative.
2. Predicting a house price from its size, age and number of rooms.
3. Labeling every word in a sentence as noun, verb, adjective, and so on.
4. Predicting tomorrow's temperature from the last 30 days of temperatures.

<details>
<summary>Show answer</summary>

1. **Order matters; one output for the whole sequence.** "Not good, just boring" and "just good, not boring" contain the same words. The network reads the whole review and gives a single verdict, so the last recurrent layer uses `return_sequences=False` (many-to-one).
2. **Order does not matter.** Size, age and rooms are three separate facts, not a sequence; shuffling the columns changes nothing as long as you do it consistently. A plain regression model or fully connected network is the right tool.
3. **Order matters; one output per time step.** Each word needs its own label, and the label depends on the neighbours ("book" is a noun in "read a book" and a verb in "book a flight"). Use `return_sequences=True` (many-to-many).
4. **Order matters; one output for the whole sequence.** A rising run of temperatures means something different from a falling one. The network reads 30 values and produces one number (many-to-one).

</details>

## Exercise 2: Watch a gradient vanish

During backpropagation through time, the learning signal is multiplied by some factor at every time step it travels back through. Suppose that factor is 0.8 in a basic RNN.

1. How strong is the signal after travelling back 10 steps? After 30 steps? (Use a calculator: 0.8 multiplied by itself 10 times, then 30 times.)
2. In an LSTM whose forget gate stays at 0.99, the signal travelling along the cell state is multiplied by 0.99 per step instead. How strong is it after 30 steps?
3. Using these numbers, explain why the basic RNN struggles with the sentence "The keys that I left on the kitchen table next to the fruit bowl yesterday evening **are** missing" when it has to choose between "is" and "are".

<details>
<summary>Show answer</summary>

1. After 10 steps: 0.8^10 ≈ **0.107**, about a tenth of the original signal. After 30 steps: 0.8^30 ≈ **0.0012**, roughly a thousandth.
2. 0.99^30 ≈ **0.74**. About three-quarters of the signal survives.
3. The choice between "is" and "are" depends on "keys", which is 15 words earlier. For the basic RNN to learn that link, the error made at the verb must travel back 15 steps, shrinking to about 0.8^15 ≈ 0.035 of its size, so the weights that handle "keys" barely get adjusted. The network is far more likely to latch onto a nearby singular word such as "bowl" or "evening". The LSTM's cell state can carry "the subject is plural" across the gap almost undamaged, because its forget gate can stay close to 1.

</details>

## Exercise 3: Write the RNN step yourself

Open the "Run it" tab and pick `exercise_3_rnn_forward.py` from the file list. The weights are given. Complete two functions:

- `rnn_step(x_t, h_prev)`: return `tanh(W_x @ x_t + W_h @ h_prev + b)`.
- `read_sentence(sentence)`: start with a hidden state of zeros and update it once for each word.

You are done when the two sentences "dog bites man" and "man bites dog" print two different, non-zero hidden states. Why are they different even though the words are the same?

<details>
<summary>Show answer</summary>

```python
import numpy as np

np.set_printoptions(precision=3, suppress=True)

vocab = ["dog", "bites", "man"]

W_x = np.array([[0.5, -0.3, 0.8],
                [-0.6, 0.9, 0.1]])
W_h = np.array([[0.4, -0.7],
                [0.6, 0.2]])
b = np.array([0.0, 0.1])


def one_hot(word):
    vector = np.zeros(len(vocab))
    vector[vocab.index(word)] = 1.0
    return vector


def rnn_step(x_t, h_prev):
    """Return the new hidden state."""
    return np.tanh(W_x @ x_t + W_h @ h_prev + b)


def read_sentence(sentence):
    """Feed the sentence to the RNN word by word; return the final hidden state."""
    h = np.zeros(2)
    for word in sentence.split():
        h = rnn_step(one_hot(word), h)
    return h


print("dog bites man ->", read_sentence("dog bites man"))
print("man bites dog ->", read_sentence("man bites dog"))
```

Expected output:

```
dog bites man -> [0.293 0.453]
man bites dog -> [-0.191 -0.4  ]
```

The hidden state after each word depends on the word *and* on the hidden state before it. Reading "dog" into an empty memory gives a different result from reading "dog" into a memory that already contains "man bites". The final state is therefore a summary of the words in the order they arrived. A model that only added up the three one-hot vectors would get `[1, 1, 1]` for both sentences and could never tell who bit whom.

</details>

## Exercise 4: How long does a memory last?

Open the "Run it" tab and pick `exercise_4_fading_memory.py` from the file list. It describes a one-number memory cell that follows the rule `memory = keep * memory + x`, which is the core of an LSTM's cell state with the forget gate fixed at `keep`. Complete `run_memory(inputs, keep)` so that it applies this rule to each input in turn and returns the final memory.

The input is a single 1.0 followed by 29 zeros. You are done when the table shows how much of that first signal is left after 30 steps for `keep` = 0.5, 0.9, 0.99 and 1.0. Which setting behaves like a forgetful basic RNN, and which like an LSTM that has decided to remember?

<details>
<summary>Show answer</summary>

```python
def run_memory(inputs, keep):
    """Process the inputs one by one and return the final memory value."""
    memory = 0.0
    for x in inputs:
        memory = keep * memory + x
    return memory


# One important signal at the very first step, followed by 29 steps of silence
inputs = [1.0] + [0.0] * 29

print(f"{'keep':>6}{'memory of first input after 30 steps':>40}")
for keep in [0.5, 0.9, 0.99, 1.0]:
    print(f"{keep:>6}{run_memory(inputs, keep):>40.6f}")
```

Expected output:

```
  keep    memory of first input after 30 steps
   0.5                                0.000000
   0.9                                0.047101
  0.99                                0.747172
   1.0                                1.000000
```

After the first step the memory holds 1.0, and each of the following 29 steps multiplies it by `keep`, so the result is `keep` to the power 29. With `keep = 0.5` the signal is gone (about 0.000000002); this is the forgetful behaviour of a basic RNN, the same shrinking you calculated in Exercise 2. With `keep = 0.99` three-quarters survive, and with `keep = 1.0` the memory is perfect. An LSTM does not fix `keep` in advance: the forget gate computes it afresh at every step from the current input and hidden state, so the network can learn to hold on to "the subject is plural" until the verb arrives and then let it go.

</details>
