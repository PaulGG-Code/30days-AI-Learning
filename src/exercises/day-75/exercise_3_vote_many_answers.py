"""
Lesson 75, Exercise 3: Voting when there are many possible answers

In the lesson the answer was 0 or 1. Most real questions have many possible
answers (here: a whole number from 0 to 99), and that changes what a vote can
do. A single chain is right only 35% of the time, less than half.

Two kinds of wrong answer are simulated:
  'scattered': a wrong chain lands on any of the 99 wrong numbers, at random.
  'tempting' : 45% of ALL chains land on one particular wrong number (a
               classic slip that every chain is prone to), 20% are scattered.

The script runs as it is, but `plurality_vote` is a placeholder that returns
the first chain's answer, so every row prints the same accuracy.
"""
import numpy as np

N_QUESTIONS, MAX_CHAINS, N_VALUES = 2000, 41, 100
P_CORRECT = 0.35      # one chain gets the right number 35% of the time


def sample_answers(pattern, seed):
    """answers[q, c] = the number chain c gives for question q.
    'scattered': a wrong chain lands on any of the 99 wrong numbers, at random.
    'tempting' : 45% of ALL chains land on one particular wrong number
                 (think of a classic slip, such as forgetting to carry),
                 and the remaining 20% are scattered."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, N_VALUES, N_QUESTIONS)
    tempting = (truth + 1 + rng.integers(0, N_VALUES - 1, N_QUESTIONS)) % N_VALUES   # never the truth
    scattered = (truth[:, None] + rng.integers(1, N_VALUES, (N_QUESTIONS, MAX_CHAINS))) % N_VALUES
    u = rng.random((N_QUESTIONS, MAX_CHAINS))
    answers = np.where(u < P_CORRECT, truth[:, None], scattered)
    if pattern == "tempting":
        answers = np.where((u >= P_CORRECT) & (u < P_CORRECT + 0.45), tempting[:, None], answers)
    return truth, answers


def plurality_vote(answers):
    """For each question (row), return the most common answer and the share
    of chains that gave it. Ties go to the smaller number."""
    # TODO 1: replace this placeholder. For each row, count how often each
    # number appears (np.bincount(row.astype(int), minlength=N_VALUES)), take the
    # most common one as the winner, and its count / number of chains as the share.
    winners = answers[:, 0].copy()                 # placeholder: just trust chain 0
    shares = np.full(len(answers), 1.0 / answers.shape[1])
    return winners, shares


for pattern in ["scattered", "tempting"]:
    truth, answers = sample_answers(pattern, seed=0)
    print(f"Wrong answers are {pattern}:")
    for k in [1, 3, 5, 11, 21, 41]:
        winners, _ = plurality_vote(answers[:, :k])
        print(f"  k = {k:2d}: accuracy {(winners == truth).mean():6.1%}")
    # TODO 2 (nothing to write, something to read): once the vote works, the
    # lines below split the questions by how strongly the 11 chains agreed.
    # Is strong agreement a sign of a right answer in both patterns?
    winners, shares = plurality_vote(answers[:, :11])
    for low, high in [(0.0, 0.3), (0.3, 0.5), (0.5, 1.01)]:
        chosen = (shares >= low) & (shares < high)
        if chosen.any():
            print(f"  k = 11, winner's share of votes in [{low:.1f}, {min(high, 1.0):.1f}): "
                  f"{chosen.sum():4d} questions, accuracy {(winners[chosen] == truth[chosen]).mean():6.1%}")
    print()
