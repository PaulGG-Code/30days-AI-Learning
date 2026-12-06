These exercises practise telling different kinds of AI apart, and let you feel the difference between rules written by hand and rules learned from examples.

## Exercise 1: Name the field

For each system, name the area of the AI landscape from today's lesson that it mainly belongs to (machine learning, natural language processing, computer vision, robotics, expert systems, or search and optimization). Some fit more than one; give the best fit and say why in a few words.

1. A phone app that tells you the name of a plant from a photo.
2. A tool that translates a restaurant menu from Japanese to English.
3. A navigation app that finds the fastest route across a city.
4. A tax program built from several thousand "if this, then that" rules written by accountants.
5. A warehouse machine that picks up parcels and carries them to the right shelf.

<details>
<summary>Show answer</summary>

1. **Computer vision.** The input is an image and the task is to recognise what is in it. (It will almost certainly be built with deep learning, so "machine learning" is also true, but vision is the more specific answer.)
2. **Natural language processing.** It works with human language. If it reads the menu from a photo, it uses computer vision first to find the text.
3. **Search and optimization.** It searches a huge number of possible routes for the best one. A* is a classic algorithm for exactly this.
4. **Expert system.** The knowledge comes from human experts and is stored as rules; nothing is learned from data.
5. **Robotics.** It senses and acts in the physical world, and it will use computer vision to see the parcels.

The point of the exercise: real products usually combine several fields, which is why the lesson calls them "interconnected continents".

</details>

## Exercise 2: Is it narrow or general?

A friend says: "My chatbot can write poems, plan a holiday and explain my tax form. That is three completely different jobs, so it must be general AI." Using today's lesson, write two or three sentences explaining why this is still narrow AI, and give one thing the chatbot cannot do that a person with those three skills could.

<details>
<summary>Show answer</summary>

All three jobs are the same underlying task: reading text and producing text. The chatbot is very broad within that one family of tasks, but that is what it was built and trained for, so it is narrow AI. General AI would mean being able to learn and carry out any intellectual task a person can.

Examples of what it cannot do that the person could: go to the tax office and hand in the form, notice by itself next spring that the tax form is due, learn to ride a bicycle, or care whether the holiday goes well. Any answer that involves acting in the world unprompted, learning a completely new kind of skill, or having goals of its own is right.

</details>

## Exercise 3: Add rules to a rule-based program

Open the "Run it" tab and pick `exercise_3_weather_rules.py` from the file list. It contains the weather adviser from today's example and five test sentences. Run it once, then:

1. Add a rule so that any sentence containing "snow" gets the answer "Build a snowman!".
2. Add a rule so that any sentence containing "windy" gets the answer "Fly a kite!".

You are done when "It's cold and snowing" gives the snowman answer and "Very windy out there" gives the kite answer. Then look at the last test sentence, "It is not cold at all". Is the program's answer sensible? Why does it give that answer?

<details>
<summary>Show answer</summary>

```python
def recommend(sentence):
    text = sentence.lower()

    # The snow rule comes first, so it wins when a sentence
    # mentions both "cold" and "snow".
    if "snow" in text:
        return "Build a snowman!"
    elif "hot" in text or "sunny" in text:
        return "It's a good day for ice cream!"
    elif "cold" in text or "rainy" in text:
        return "Perhaps a hot cup of tea is in order."
    elif "windy" in text:
        return "Fly a kite!"
    else:
        return "I'm not sure what to recommend. Tell me more!"


test_sentences = [
    "It's hot today",
    "A cold and rainy morning",
    "It's cold and snowing",
    "Very windy out there",
    "It is not cold at all",
]

for sentence in test_sentences:
    print(f"{sentence:26} -> {recommend(sentence)}")
```

Expected output:

```
It's hot today             -> It's a good day for ice cream!
A cold and rainy morning   -> Perhaps a hot cup of tea is in order.
It's cold and snowing      -> Build a snowman!
Very windy out there       -> Fly a kite!
It is not cold at all      -> Perhaps a hot cup of tea is in order.
```

The order of the rules matters. "It's cold and snowing" contains both "cold" and "snow", and the program returns the answer of the first rule that matches, so the snow rule has to be checked before the cold rule.

"It is not cold at all" still gets the tea answer, which is wrong. The program does not understand the sentence; it only checks whether the letters "cold" appear in it. You could add another rule for "not cold", but then "not very cold", "hardly cold" and "anything but cold" would each need their own rule. This is the basic weakness of hand-written rules: the author has to think of every case in advance.

</details>

## Exercise 4: Let the program learn its own rules

Open the "Run it" tab and pick `exercise_4_learn_from_examples.py`. This program has no weather rules at all. Instead it has eight example sentences, each labelled with the right answer ("ice cream" or "tea"). The `predict` function is already written: it adds up, for each word in a new sentence, how often that word was seen with each answer.

Your task is to finish the `train` function so that it counts how many times each word appears with each answer. You are done when the program reports 20 words learned and gives an answer other than "not sure" for the first three test sentences.

<details>
<summary>Show answer</summary>

```python
# Each example is (sentence, correct answer)
examples = [
    ("it is hot and sunny", "ice cream"),
    ("what a scorching afternoon", "ice cream"),
    ("so warm and sunny today", "ice cream"),
    ("blazing hot outside", "ice cream"),
    ("cold and rainy morning", "tea"),
    ("it is freezing today", "tea"),
    ("a chilly rainy evening", "tea"),
    ("so cold outside", "tea"),
]


def train(examples):
    """Count how often each word appears with each answer.

    Should return a dictionary like:
        {"hot": {"ice cream": 2, "tea": 0}, "cold": {"ice cream": 0, "tea": 2}, ...}
    """
    counts = {}
    for sentence, answer in examples:
        for word in sentence.split():
            if word not in counts:
                counts[word] = {"ice cream": 0, "tea": 0}
            counts[word][answer] += 1
    return counts


def predict(counts, sentence):
    """Add up the counts of every known word and pick the answer with the higher total."""
    scores = {"ice cream": 0, "tea": 0}
    for word in sentence.lower().split():
        if word in counts:
            scores["ice cream"] += counts[word]["ice cream"]
            scores["tea"] += counts[word]["tea"]
    if scores["ice cream"] > scores["tea"]:
        return "ice cream"
    if scores["tea"] > scores["ice cream"]:
        return "tea"
    return "not sure"


counts = train(examples)
print(f"Words learned: {len(counts)}")

for sentence in ["a scorching day", "freezing and chilly", "warm afternoon", "it is windy"]:
    print(f"{sentence:20} -> {predict(counts, sentence)}")
```

Expected output:

```
Words learned: 20
a scorching day      -> ice cream
freezing and chilly  -> tea
warm afternoon       -> ice cream
it is windy          -> not sure
```

Nobody wrote a rule saying "scorching means ice cream". The program worked it out from the examples, and it can now handle sentences such as "warm afternoon" that are not in the examples and that the Exercise 3 program would not understand. That is the idea behind machine learning. To make the program better you do not write more rules, you give it more examples.

"it is windy" gets "not sure" because "it" and "is" were seen equally often with both answers and "windy" was never seen at all. A learning program knows nothing about things that are missing from its data, which is why tomorrow's lesson is about data.

</details>
