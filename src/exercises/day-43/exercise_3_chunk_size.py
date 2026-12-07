"""
Lesson 43, Exercise 3: How big should a chunk be?

The handbook below is one long string. Cut it into chunks of different sizes,
retrieve the best chunk for each question, and measure two things:
  - hit rate: how often the retrieved chunk contains the answer
  - words:    how many words we would paste into the prompt

The script runs as it is, but `evaluate` returns placeholders (0.00 and 0)
until you complete the TODOs.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HANDBOOK = (
    "Base camp sits at 2,400 metres beside Lake Orrin. Every team signs the camp log "
    "when it leaves and again when it returns. Every team on the mountain radios base "
    "camp at 08:00 and 18:00. If a team misses two check-ins in a row, the camp leader "
    "starts the search plan. Water from Lake Orrin must be boiled for three minutes or "
    "filtered before drinking. Meltwater from snow needs the same treatment. Store all "
    "food in the steel lockers at night. Marmots chew through tent fabric to reach "
    "snacks left in rucksacks. The turnaround time on summit day is 13:00. Whoever has "
    "not reached the top by then turns back, however close they are. On the glacier "
    "everyone travels roped in teams of three, at least 10 metres apart. Crevasses are "
    "often hidden under fresh snow. The solar charging station runs from 10:00 to "
    "16:00. Each person may charge one device at a time, and headlamp batteries have "
    "priority over phones. Each climber needs a park permit. It costs 40 crowns and is "
    "checked at the ranger hut at the trailhead. A helicopter can land only at base "
    "camp, in daylight, with wind below 30 kilometres per hour. An injured climber "
    "higher up must first be carried down by stretcher. Sunlight reflected from snow "
    "burns skin and eyes quickly. Wear glacier glasses and put on sun cream every two "
    "hours, even under cloud."
)

# (question, a short string that the right chunk must contain)
QUESTIONS = [
    ("What time is the turnaround on summit day?", "13:00"),
    ("How long must lake water be boiled?", "three minutes"),
    ("How much does the park permit cost?", "40 crowns"),
    ("How far apart do teams travel on the glacier?", "10 metres"),
    ("When do teams radio base camp?", "08:00 and 18:00"),
    ("In what wind can a helicopter land?", "30 kilometres"),
    ("How often should I put on sun cream?", "every two"),
    ("Where should food be stored at night?", "steel lockers"),
]


def chunk_words(text, size, overlap=0):
    """Cut text into chunks of `size` words; neighbours share `overlap` words."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)
            if i == 0 or i + overlap < len(words)]


def evaluate(size, overlap):
    """Return (hit rate, average words in the retrieved chunk) for one setting."""
    chunks = chunk_words(HANDBOOK, size, overlap)

    # TODO 1: build a TfidfVectorizer(stop_words="english"), fit it on `chunks`
    #         and keep the matrix it returns as the index.

    # TODO 2: for every (question, answer) pair in QUESTIONS:
    #           - compute the cosine similarity between the question and every chunk
    #           - take the chunk with the highest score (np.argmax)
    #           - record whether `answer` is inside that chunk (a hit)
    #           - record how many words that chunk has
    #         Return the mean of the hits and the mean of the word counts.
    return 0.0, 0.0   # placeholder


total = len(HANDBOOK.split())
# TODO 3: add more settings to try: (6, 0), (12, 0), (12, 6), (20, 10), (40, 0), (40, 20), (80, 0)
SETTINGS = [(total, 0)]   # (size, overlap); this one is "the whole handbook as one chunk"
print(f"The handbook has {total} words.\n")
print(" size  overlap  chunks  hit rate  words sent")
for size, overlap in SETTINGS:
    hit_rate, words = evaluate(size, overlap)
    n_chunks = len(chunk_words(HANDBOOK, size, overlap))
    print(f" {size:>4}  {overlap:>7}  {n_chunks:>6}  {hit_rate:>8.2f}  {words:>10.0f}")
