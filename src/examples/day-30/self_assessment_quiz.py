"""
Day 30 Example: Self-Assessment Quiz and Study Plan

Twelve questions, three for each part of the course. The script marks your
answers and tells you which days are worth revisiting before you move on.

How to use it:
  1. Run it once to see the questions.
  2. Put your answers (a, b or c) into MY_ANSWERS below.
  3. Run it again to see your score and a study plan.
"""

# Your answers go here: question number -> "a", "b" or "c". "" means not answered yet.
MY_ANSWERS = {
    1: "", 2: "", 3: "",
    4: "", 5: "", 6: "",
    7: "", 8: "", 9: "",
    10: "", 11: "", 12: "",
}

# (part of the course, day to revisit, question, options, correct option, explanation)
QUESTIONS = [
    ("Foundations", 3, "You have 5,000 emails already marked spam / not spam and want to mark new ones. This is...",
     ["a) unsupervised learning", "b) supervised learning", "c) reinforcement learning"], "b",
     "The emails come with labels, so the model learns from labelled examples."),
    ("Foundations", 5, "A model scores 99% on its training data and 70% on test data. The most likely problem is...",
     ["a) overfitting", "b) underfitting", "c) the test set is too easy"], "a",
     "A large gap between training and test scores means it memorised rather than generalised."),
    ("Foundations", 5, "Only 1 patient in 100 has a disease. A model that always says 'healthy' has...",
     ["a) low accuracy and high recall", "b) high accuracy and zero recall", "c) high precision and high recall"], "b",
     "It is right 99% of the time but finds none of the sick patients."),
    ("Deep learning and language", 8, "Which network type was designed for images?",
     ["a) RNN", "b) CNN", "c) K-Means"], "b",
     "Convolutional layers look for local patterns such as edges and shapes."),
    ("Deep learning and language", 11, "Why are word embeddings more useful than one-hot vectors?",
     ["a) they are longer", "b) similar words get similar vectors", "c) they need no training"], "b",
     "Embeddings place words with related meanings close together."),
    ("Deep learning and language", 13, "What lets a Transformer relate any two words in a sentence directly?",
     ["a) self-attention", "b) pooling", "c) a hidden state passed word by word"], "a",
     "Self-attention compares every position with every other position in one step."),
    ("LLMs", 16, "During pre-training, a GPT-style (decoder-only) model learns to...",
     ["a) fill in masked words using both sides", "b) predict the next token", "c) rank web pages"], "b",
     "Next-token prediction is the causal language modelling objective."),
    ("LLMs", 17, "You show an LLM three worked examples in the prompt before your real question. This is...",
     ["a) fine-tuning", "b) few-shot prompting", "c) pre-training"], "b",
     "The examples live in the prompt; the model's weights do not change."),
    ("LLMs", 18, "Fine-tuning differs from prompt engineering because it...",
     ["a) changes the model's weights", "b) needs no data", "c) only works on images"], "a",
     "Fine-tuning continues training on your own examples."),
    ("Agents, ethics and practice", 20, "What turns an LLM into an agent?",
     ["a) a bigger context window", "b) a loop in which it can use tools and act on the results", "c) a friendlier tone"], "b",
     "Agents reason, act through tools, observe the result and repeat."),
    ("Agents, ethics and practice", 23, "A loan model approves one group far less often than another equally qualified group. This is a problem of...",
     ["a) latency", "b) fairness / bias", "c) tokenization"], "b",
     "Unequal outcomes for comparable people are the core of the bias problem."),
    ("Agents, ethics and practice", 27, "The inputs your deployed model receives slowly stop looking like its training data. This is...",
     ["a) data drift", "b) overfitting", "c) fine-tuning"], "a",
     "Drift is why deployed models need monitoring and, sometimes, retraining."),
]

def run_quiz(answers):
    answered = sum(1 for a in answers.values() if a)
    scores, totals, revisit = {}, {}, {}
    print("=== Self-assessment quiz ===")
    for number, (part, day, question, options, correct, why) in enumerate(QUESTIONS, start=1):
        given = answers.get(number, "").strip().lower()
        totals[part] = totals.get(part, 0) + 1
        scores.setdefault(part, 0)
        print(f"\nQ{number} [{part}] {question}")
        for option in options:
            print(f"    {option}")
        if not given:
            print("    your answer: (none yet)")
            revisit.setdefault(part, []).append(day)
        elif given == correct:
            scores[part] += 1
            print(f"    your answer: {given} - correct. {why}")
        else:
            revisit.setdefault(part, []).append(day)
            print(f"    your answer: {given} - not quite, it is {correct}. {why}")

    print("\n=== Your results ===")
    if answered == 0:
        print("No answers yet. Fill in MY_ANSWERS at the top of the file and run again.")
        return
    for part in totals:
        bar = "#" * scores[part] + "." * (totals[part] - scores[part])
        print(f"  {part:<28} {scores[part]}/{totals[part]}  [{bar}]")
    total = sum(scores.values())
    print(f"  {'Total':<28} {total}/{len(QUESTIONS)}")

    print("\n=== Study plan ===")
    if not revisit:
        print("  Nothing to revisit. Pick a project from today's lesson and start building.")
    for part, days in revisit.items():
        days_text = ", ".join(f"Day {d}" for d in sorted(set(days)))
        print(f"  {part}: revisit {days_text}")

run_quiz(MY_ANSWERS)
