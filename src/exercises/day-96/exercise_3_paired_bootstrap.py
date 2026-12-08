"""
Lesson 96, Exercise 3: A paired bootstrap for two assistants on the same questions

The lesson paired RUNS by seed. Evaluation has the same structure: two
assistants answer the SAME questions, and some questions are easy for
everyone and some hard for everyone. Comparing the two accuracies as if they
came from different question sets throws that pairing away.

Below, two simulated assistants answer the same 300 questions. B is truly
better by about 6 points of accuracy. Build both bootstrap intervals for the
difference and see which one can tell.

The script runs as it is and prints the two accuracies; the intervals are TODO.
"""
import numpy as np

# --- Two assistants answer the same 300 evaluation questions (simulated) ---------------
# Every question has an "ease". An assistant gets a question right when the ease,
# plus a little luck of its own, clears that assistant's bar. B's bar is lower.
N_QUESTIONS = 300
rng = np.random.default_rng(9)
ease = rng.normal(size=N_QUESTIONS)
right_a = (ease + 0.3 * rng.normal(size=N_QUESTIONS) > -0.55).astype(float)   # 1 = correct
right_b = (ease + 0.3 * rng.normal(size=N_QUESTIONS) > -0.75).astype(float)

gain = right_b.mean() - right_a.mean()
print(f"accuracy of A {right_a.mean():.1%}, of B {right_b.mean():.1%}, difference {gain:+.1%}")

# TODO 1: count the four kinds of question: both right, both wrong, only A right,
#         only B right. Print the four counts. Which of them carry the information
#         about which assistant is better?

N_RESAMPLES = 10000
rng = np.random.default_rng(0)

# TODO 2: UNPAIRED bootstrap. Pretend the assistants were tested on different
#         questions: draw one table of random question numbers for A and another
#         for B, each of shape (N_RESAMPLES, N_QUESTIONS), using
#         rng.integers(0, N_QUESTIONS, size=...). For every resample compute
#         accuracy of B minus accuracy of A. Keep the 10000 differences.

# TODO 3: PAIRED bootstrap. Draw ONE table of question numbers and use it for
#         both assistants, so each question's two results stay together.
#         (Shortcut: resample the per-question differences right_b - right_a.)

# TODO 4: for each method print the 95% interval (np.percentile with
#         [2.5, 97.5]), its width, and whether it excludes zero.
print("intervals: not computed yet")
