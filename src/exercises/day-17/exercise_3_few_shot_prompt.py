"""
Day 17, Exercise 3: Build a few-shot prompt with code

Applications rarely type prompts by hand; they assemble them from parts.
Write build_few_shot_prompt() so that it produces a prompt with:
  1. the instruction on the first line, then a blank line
  2. every example as two lines ("Review: ..." and "Sentiment: ..."), each
     example followed by a blank line
  3. the new review, with "Sentiment:" left open for the model to complete
"""

instruction = "Classify the sentiment of each review as Positive or Negative."
examples = [
    ("The plot kept me on the edge of my seat.", "Positive"),
    ("I fell asleep halfway through.", "Negative"),
    ("A warm, funny film with a great cast.", "Positive"),
]
new_review = "The jokes were stale and the ending made no sense."


def build_few_shot_prompt(instruction, examples, new_review):
    lines = [instruction, ""]
    # TODO 1: for every (review, sentiment) pair add three lines:
    #         "Review: <review>", "Sentiment: <sentiment>" and an empty line.
    # TODO 2: add the new review as "Review: <new_review>" and finish with
    #         the line "Sentiment:" so the model knows what to write next.
    return "\n".join(lines)


prompt = build_few_shot_prompt(instruction, examples, new_review)
print(prompt)
print("-" * 40)
print("Examples in prompt:", prompt.count("Sentiment: "))
print("Ends with an open slot:", prompt.endswith("Sentiment:"))
