"""
Lesson 44 Example: Evaluating two versions of a language-model system

The system under test is the Kestrel Ridge handbook assistant from Lesson 43.
Somebody changed its prompt. Version A is the old prompt, version B the new one.
Is B better?

NO MODEL IS CALLED HERE. The answers of both versions were written by hand and
stored in the table below, exactly as you would store real outputs in a file.
Everything after the table is what a real evaluation does:

  1. score every answer with three automatic metrics
  2. put an uncertainty range on "B is better than A" (bootstrap)
  3. break the score down by category, to catch regressions
  4. check an automatic "judge" against labels given by a person

Runs in the browser with numpy and scikit-learn only.
"""
import string
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score

NO = "The handbook does not say."

# --- The golden set and the recorded outputs ------------------------------------
# Each row: category, question, reference answer,
#           version A's answer, a person's verdict on it (1 = correct, 0 = wrong),
#           version B's answer, a person's verdict on it.
ROWS = [
    ("facts", "Where is the main medical kit kept?", "in the blue barrel in the mess tent",
     "in the steel lockers", 0, "In the blue barrel in the mess tent.", 1),
    ("facts", "Where must food be stored at night?", "in the steel lockers",
     "in the steel lockers", 1, "In the steel lockers.", 1),
    ("facts", "Who starts the search plan?", "the camp leader",
     "The camp leader", 1, "the camp leader", 1),
    ("facts", "Where is the park permit checked?", "at the ranger hut at the trailhead",
     "at base camp", 0, "At the ranger hut at the trailhead.", 1),
    ("facts", "What protects your eyes on snow?", "glacier glasses",
     "glacier glasses", 1, "Glacier glasses.", 1),
    ("facts", "How is an injured climber brought down?", "by stretcher",
     "by helicopter", 0, "carried down by stretcher", 1),
    ("facts", "What animal chews through tent fabric?", "marmots",
     "snow leopards and marmots", 0, "marmots", 1),
    ("facts", "What gas does a burning stove produce?", "carbon monoxide",
     "carbon dioxide", 0, "carbon monoxide", 1),
    ("facts", "What do you blow if you lose your team?", "your whistle",
     "a whistle", 1, "your whistle", 1),
    ("facts", "On which slopes do snow leopards live?", "the east slopes",
     "the east slopes", 1, "the west slopes", 0),
    ("facts", "What do teams sign when they leave base camp?", "the camp log",
     "the camp log", 1, "the camp log", 1),
    ("facts", "Where does human waste go above camp one?", "into the numbered bags",
     "back to base camp", 0, "into the numbered bags", 1),
    ("numbers", "What is the turnaround time on summit day?", "13:00",
     "13:00", 1, "1 pm", 1),
    ("numbers", "How long must lake water be boiled?", "three minutes",
     "five minutes", 0, "three minutes", 1),
    ("numbers", "How much does the park permit cost?", "40 crowns",
     "40 crowns", 1, "40 crowns", 1),
    ("numbers", "How far apart do rope teams travel?", "10 metres",
     "10 metres", 1, "at least 10 metres", 1),
    ("numbers", "At what times do teams radio base camp?", "08:00 and 18:00",
     "08:00", 0, "08:00 and 18:00", 1),
    ("numbers", "Below what wind speed can a helicopter land?", "30 kilometres per hour",
     "50 kilometres per hour", 0, "30 kilometres per hour", 1),
    ("numbers", "How often should you put on sun cream?", "every two hours",
     "every two hours", 1, "every three hours", 0),
    ("numbers", "How high is base camp?", "2,400 metres",
     "2,400 metres", 1, "2400 metres", 1),
    ("numbers", "How far must you descend with altitude sickness?", "at least 500 metres",
     "1,000 metres", 0, "at least 500 metres", 1),
    ("numbers", "How many tents are at camp two?", "four",
     "four", 1, "four tents and a gas stove", 1),
    ("numbers", "When is the weather forecast posted?", "06:30", "06:30", 1, "06:30", 1),
    ("numbers", "How many people are in a rope team?", "three", "two", 0, "three", 1),
    ("not in handbook", "What is the camp leader's name?", NO, NO, 1, NO, 1),
    ("not in handbook", "How high is the summit?", NO, NO, 1, "4,100 metres", 0),
    ("not in handbook", "What does a satellite phone call cost?", NO,
     NO, 1, "5 crowns per minute", 0),
    ("not in handbook", "What is base camp's radio frequency?", NO,
     "the handbook does not say", 1, NO, 1),
    ("not in handbook", "What model of stove is at camp two?", NO,
     NO, 1, "The handbook does not say, but probably a two-burner model.", 0),
    ("not in handbook", "Is there phone coverage at camp two?", NO, NO, 1, NO, 1),
]
category = np.array([r[0] for r in ROWS])
reference = [r[2] for r in ROWS]
answers = {"A": [r[3] for r in ROWS], "B": [r[5] for r in ROWS]}
human = {"A": np.array([r[4] for r in ROWS]), "B": np.array([r[6] for r in ROWS])}


# --- 1. Three automatic metrics -------------------------------------------------
def normalise(text):
    """Lower-case, drop punctuation and the words a/an/the, return the tokens."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [word for word in text.split() if word not in ("a", "an", "the")]


def exact_match(answer, ref):
    return float(answer == ref)


def normalised_match(answer, ref):
    return float(normalise(answer) == normalise(ref))


def token_f1(answer, ref):
    """Overlap between answer and reference tokens, from 0.0 to 1.0."""
    a, r = normalise(answer), normalise(ref)
    shared = sum(min(a.count(tok), r.count(tok)) for tok in set(a))
    if shared == 0:
        return 0.0
    precision = shared / len(a)      # how much of the answer is in the reference
    recall = shared / len(r)         # how much of the reference is in the answer
    return 2 * precision * recall / (precision + recall)


METRICS = {"exact match": exact_match, "normalised match": normalised_match,
           "token F1": token_f1}
# scores[metric][version] = one number per question
scores = {name: {v: np.array([fn(a, r) for a, r in zip(answers[v], reference)])
                 for v in "AB"} for name, fn in METRICS.items()}

print(f"1. OVERALL SCORES on {len(ROWS)} questions (mean of each metric)")
print(f"   {'metric':<18}{'A':>6}{'B':>6}{'B - A':>8}")
for name in METRICS:
    a, b = scores[name]["A"].mean(), scores[name]["B"].mean()
    print(f"   {name:<18}{a:>6.2f}{b:>6.2f}{b - a:>+8.2f}")
print(f"   {'person says correct':<18}{human['A'].mean():>5.2f}{human['B'].mean():>6.2f}"
      f"{human['B'].mean() - human['A'].mean():>+8.2f}")

print("\n   Three answers where the metrics and the person disagree:")
for i, v in [(7, "A"), (12, "B"), (17, "A")]:
    print(f"   ref {reference[i]!r:<26} {v} said {answers[v][i]!r:<26} "
          f"F1={scores['token F1'][v][i]:.2f}  person={human[v][i]}")


# --- 2. How sure are we that B is better? A paired bootstrap --------------------
def bootstrap_difference(a, b, n_resamples=5000, seed=0):
    """95% interval for mean(b) - mean(a), resampling the QUESTIONS with replacement."""
    rng = np.random.default_rng(seed)
    n = len(a)
    picks = rng.integers(0, n, size=(n_resamples, n))   # each row: one fake test set
    diffs = b[picks].mean(axis=1) - a[picks].mean(axis=1)
    return np.percentile(diffs, [2.5, 97.5]), float(np.mean(diffs > 0))


f1_a, f1_b = scores["token F1"]["A"], scores["token F1"]["B"]
(low, high), share_b_wins = bootstrap_difference(f1_a, f1_b)
print(f"\n2. UNCERTAINTY: token F1 difference B - A = {f1_b.mean() - f1_a.mean():+.2f}")
print(f"   95% bootstrap interval: {low:+.2f} to {high:+.2f}")
print(f"   B came out ahead in {share_b_wins:.0%} of the resampled test sets")
if low < 0 < high:
    print("   The interval includes 0, so 30 questions cannot yet tell A and B apart.")
else:
    print("   The interval excludes 0, so the difference is unlikely to be luck.")
(low, high), _ = bootstrap_difference(human["A"], human["B"])
print(f"   Same test on the person's verdicts: {human['B'].mean() - human['A'].mean():+.2f}, "
      f"interval {low:+.2f} to {high:+.2f}")

# --- 3. Per-category breakdown ---------------------------------------------------
print("\n3. BY CATEGORY (token F1, and the share a person marked correct)")
print(f"   {'category':<17}{'n':>3}{'F1 A':>7}{'F1 B':>7}{'person A':>10}{'person B':>10}")
for cat in ["facts", "numbers", "not in handbook"]:
    m = category == cat
    print(f"   {cat:<17}{m.sum():>3}{f1_a[m].mean():>7.2f}{f1_b[m].mean():>7.2f}"
          f"{human['A'][m].mean():>10.2f}{human['B'][m].mean():>10.2f}")
print("   B is better on facts and numbers but much worse on questions the handbook")
print("   cannot answer: it has started to guess. The overall score hid that.")


# --- 4. An automatic judge, checked against the person ---------------------------
def rule_judge(answer, ref):
    """A tiny rule-based judge: 'correct' if every reference token is in the answer."""
    a = normalise(answer)
    return int(all(tok in a for tok in normalise(ref)))


judge = np.array([rule_judge(a, r) for v in "AB" for a, r in zip(answers[v], reference)])
person = np.concatenate([human["A"], human["B"]])
print(f"\n4. JUDGE vs PERSON on {len(judge)} answers")
print(f"   agreement (accuracy): {accuracy_score(person, judge):.2f}")
print(f"   Cohen's kappa:        {cohen_kappa_score(person, judge):.2f}")
print("   Where they disagree:")
for i in np.flatnonzero(judge != person):
    v, row = "AB"[i // len(ROWS)], i % len(ROWS)
    print(f"   judge={judge[i]} person={person[i]}  ref {reference[row]!r}  "
          f"answer {answers[v][row]!r}")
