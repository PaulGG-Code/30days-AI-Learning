These exercises practise the two skills of this lesson: diagnosing a retrieval pipeline from its numbers, and measuring a design choice (chunk size, a second retriever) instead of guessing.

## Exercise 1: Which half is broken?

A team runs a "chat with our policies" assistant built with retrieval. Each prompt holds the top 5 passages. On a test set of 200 real staff questions they measure two things: recall@5 of the retriever is 0.93, and a reviewer judges 61% of the final answers correct. One engineer proposes switching to a better embedding model; another proposes working on the prompt and the way passages are presented. Which proposal is more likely to help, and what would you look at first? Then answer the same question for a different system with recall@5 of 0.48 and 45% of answers correct.

<details>
<summary>Show answer</summary>

**First system.** For 93% of questions the right passage was already in the prompt, yet only 61% of answers were correct. At least a third of the questions had the evidence in front of the model and still went wrong, so the generation half is the weak one. A better embedding model can lift recall from 0.93 to at most 1.00, which cannot explain or repair a gap of 32 points. Work on the second proposal. Look first at the failures where the right passage was retrieved: is it buried among four irrelevant passages (try passing fewer, or only those above a score threshold), is the chunk cut so that the key sentence lacks its context, or does the prompt fail to tell the model to answer only from the passages?

**Second system.** With recall@5 of 0.48 the model has no chance on about half the questions, and 45% correct is roughly what that ceiling allows. Here retrieval is the bottleneck: changing the prompt cannot supply a passage that is not there. Look at the missed questions: do they use different words from the documents (try embeddings or hybrid search), or are the chunks too large or too small?

The general rule: measure retrieval separately, and fix the half that the numbers point to.

</details>

## Exercise 2: Two retrievers, one prompt budget

Two retrievers are tested on the same ten questions. Each question has exactly one relevant passage, and these are the ranks at which each retriever returned it:

```
Retriever A:  1, 1, 1, 1, 1, 1, 9, 12, 15, 30
Retriever B:  2, 3, 2, 3, 2, 3, 2,  3,  2,  3
```

Compute recall@1, recall@3 and MRR for each. Your prompt has room for three passages. Which retriever would you choose, and would your choice change if the prompt had room for only one?

<details>
<summary>Show answer</summary>

**Retriever A.** Six of ten are at rank 1, and none of the others is in the top 3: recall@1 = 0.60, recall@3 = 0.60. MRR = (6 × 1 + 1/9 + 1/12 + 1/15 + 1/30) / 10 = (6 + 0.111 + 0.083 + 0.067 + 0.033) / 10 = 0.63.

**Retriever B.** None is at rank 1, all ten are in the top 3: recall@1 = 0.00, recall@3 = 1.00. MRR = (5 × 1/2 + 5 × 1/3) / 10 = (2.5 + 1.667) / 10 = 0.42.

With room for three passages, choose B. What matters is whether the right passage reaches the prompt, and B gets it there every time while A fails on four questions in ten. A has the higher MRR (0.63 against 0.42), which shows why one number is not enough: MRR rewards putting the passage first, and that is not what this system needs.

With room for one passage the choice reverses: A answers 60% of questions and B none. The right metric is the one that matches how the results will be used, so decide on `k` first and then read recall at that `k`. (A sensible next step would be to combine the two, as in exercise 4, or to put a reranker after B.)

</details>

## Exercise 3: How big should a chunk be?

Open the "Run it" tab and pick `exercise_3_chunk_size.py` from the file list. It holds a 233-word stretch of the handbook as one string, eight questions (each with a short string the right chunk must contain), and the lesson's `chunk_words` function. As given, `evaluate` returns placeholders. Complete it so that, for a chunk size and overlap, it chunks the handbook, indexes the chunks with TF-IDF, retrieves the single best chunk for each question, and returns the hit rate (how often that chunk contains the answer) and the average number of words in the retrieved chunk. Then add the settings listed in TODO 3. You are done when the table has eight rows and you can name the setting that finds every answer with the fewest words sent to the model.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 43, Exercise 3: How big should a chunk be?

The handbook below is one long string. Cut it into chunks of different sizes,
retrieve the best chunk for each question, and measure two things:
  - hit rate: how often the retrieved chunk contains the answer
  - words:    how many words we would paste into the prompt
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
    vectorizer = TfidfVectorizer(stop_words="english")
    index = vectorizer.fit_transform(chunks)
    hits, words = [], []
    for question, answer in QUESTIONS:
        scores = cosine_similarity(vectorizer.transform([question]), index)[0]
        best = chunks[int(np.argmax(scores))]
        hits.append(answer in best)
        words.append(len(best.split()))
    return float(np.mean(hits)), float(np.mean(words))


total = len(HANDBOOK.split())
SETTINGS = [(6, 0), (12, 0), (12, 6), (20, 10), (40, 0), (40, 20), (80, 0), (total, 0)]
print(f"The handbook has {total} words.\n")
print(" size  overlap  chunks  hit rate  words sent")
for size, overlap in SETTINGS:
    hit_rate, words = evaluate(size, overlap)
    n_chunks = len(chunk_words(HANDBOOK, size, overlap))
    print(f" {size:>4}  {overlap:>7}  {n_chunks:>6}  {hit_rate:>8.2f}  {words:>10.0f}")
```

Expected output:

```text
The handbook has 233 words.

 size  overlap  chunks  hit rate  words sent
    6        0      39      0.00           6
   12        0      20      0.38          12
   12        6      38      0.50          12
   20       10      23      0.88          19
   40        0       6      0.88          39
   40       20      11      1.00          39
   80        0       3      0.88          77
  233        0       1      1.00         233
```

Chunks of 6 words never contain both the words that match the question and the answer itself, so the hit rate is zero. At 12 words overlap already helps (0.38 becomes 0.50). Chunks of 40 words with an overlap of 20 find every answer while sending 39 words; treating the whole handbook as one chunk also "finds" every answer, but sends 233 words every time, and on a real handbook that would be the entire book.

Two cautions. The table is not smooth: 80-word chunks do worse than 40-word chunks with overlap, because where the cuts happen to fall matters. And with eight questions each one is worth 0.12, so 0.88 and 1.00 differ by a single question. Use a table like this to rule out clearly bad settings (6 and 12 words here), not to crown a winner by one question.

</details>

## Exercise 4: Hybrid search with reciprocal rank fusion

Open the "Run it" tab and pick `exercise_4_hybrid_search.py`. It extends the lesson's example: the same 20 passages, the same 12 test questions, and the word-based retriever, which scores recall@3 = 0.75. Add a second retriever that compares character n-grams (pieces of words 3 to 5 letters long), then write `rank_hybrid`, which merges the two rankings with **reciprocal rank fusion**: every passage receives `1 / (c + position)` from each ranking it appears in (with `c = 60`, and position 1 for the top), and the passages are sorted by the sum. You are done when the three rows show different numbers, the hybrid reaches recall@3 = 0.92, and the phone-charging question moves from last place into the top three.

<details>
<summary>Show answer</summary>

```python
"""
Lesson 43, Exercise 4: Hybrid search with reciprocal rank fusion

The lesson's word-based retriever fails on questions whose words differ from
the handbook's. Here you add a second retriever that compares pieces of
words (character n-grams), then fuse the two rankings into one.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PASSAGES = {
    "P01": "Base camp sits at 2,400 metres beside Lake Orrin. Every team signs the camp log when it leaves and again when it returns.",
    "P02": "Every team on the mountain radios base camp at 08:00 and 18:00. If a team misses two check-ins in a row, the camp leader starts the search plan.",
    "P03": "Water from Lake Orrin must be boiled for three minutes or filtered before drinking. Meltwater from snow needs the same treatment.",
    "P04": "Store all food in the steel lockers at night. Marmots chew through tent fabric to reach snacks left in rucksacks.",
    "P05": "Headache, nausea and dizziness above 3,000 metres are symptoms of altitude sickness. Stop climbing, rest, and descend at least 500 metres if they do not ease within two hours.",
    "P06": "A person who is shivering hard, slurring words or stumbling may have hypothermia. Get them out of the wind, replace wet clothing with dry layers and give warm sweet drinks.",
    "P07": "The turnaround time on summit day is 13:00. Whoever has not reached the top by then turns back, however close they are.",
    "P08": "On the glacier everyone travels roped in teams of three, at least 10 metres apart. Crevasses are often hidden under fresh snow.",
    "P09": "The weather forecast is posted on the board at 06:30. Nobody leaves for the upper mountain if the ridge wind forecast is above 50 kilometres per hour.",
    "P10": "The solar charging station runs from 10:00 to 16:00. Each person may charge one device at a time, and headlamp batteries have priority over phones.",
    "P11": "Carry all rubbish back to base camp. Human waste above camp one goes into the numbered bags, which are flown out at the end of the season.",
    "P12": "The main medical kit is in the blue barrel in the mess tent. Each rope team also carries a first aid pouch with bandages, blister plasters and painkillers.",
    "P13": "Camp two is at 3,650 metres on a rock shelf below the ridge. It has four tents and a gas stove but no stored food.",
    "P14": "Never light a stove inside a closed tent. Burning gas produces carbon monoxide, which has no smell and can kill a sleeping person.",
    "P15": "Each climber needs a park permit. It costs 40 crowns and is checked at the ranger hut at the trailhead.",
    "P16": "Snow leopards live on the east slopes. They avoid people; if you see one, stay still, keep your distance and report the sighting to the camp leader.",
    "P17": "If you are separated from your team in poor visibility, stop where you are, put on your warmest layer and blow your whistle three times every minute.",
    "P18": "A helicopter can land only at base camp, in daylight, with wind below 30 kilometres per hour. An injured climber higher up must first be carried down by stretcher.",
    "P19": "Check crampons and boots the evening before a climb. A loose crampon strap is the most common cause of slips on the ice slope above camp one.",
    "P20": "Sunlight reflected from snow burns skin and eyes quickly. Wear glacier glasses and put on sun cream every two hours, even under cloud.",
}
ids = list(PASSAGES)
texts = list(PASSAGES.values())

EVAL_SET = [
    ("What time is the turnaround on summit day?", "P07", "same words"),
    ("How long must lake water be boiled?", "P03", "same words"),
    ("How much does the park permit cost?", "P15", "same words"),
    ("Where is the main medical kit kept?", "P12", "same words"),
    ("What happens if a team misses its radio check-ins?", "P02", "same words"),
    ("What are the symptoms of altitude sickness?", "P05", "same words"),
    ("How far apart do we travel on the glacier?", "P08", "same words"),
    ("Can a helicopter fly up to camp two?", "P18", "same words"),
    ("My tent mate is freezing and talking strangely. How do I help?", "P06", "paraphrased"),
    ("Where does our trash go?", "P11", "paraphrased"),
    ("Is cooking in the tent dangerous?", "P14", "paraphrased"),
    ("When can I plug in my phone?", "P10", "paraphrased"),
]


def make_ranker(vectorizer):
    """Fit a vectorizer on the passages; return a function question -> ranked ids.

    Only passages with a score above zero are returned, best first.
    """
    index = vectorizer.fit_transform(texts)

    def rank(question):
        scores = cosine_similarity(vectorizer.transform([question]), index)[0]
        return [ids[i] for i in np.argsort(-scores) if scores[i] > 0]
    return rank


# Retriever 1: whole words (the lesson's retriever).
rank_by_words = make_ranker(TfidfVectorizer(stop_words="english"))

# Retriever 2: pieces of words, 3 to 5 characters long. "phone" and "phones"
# share most of their pieces, so this retriever forgives small spelling changes.
rank_by_pieces = make_ranker(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))


def rank_hybrid(question, c=60):
    """Reciprocal rank fusion: add up 1 / (c + rank) over both rankings."""
    fused = {}
    for ranking in (rank_by_words(question), rank_by_pieces(question)):
        for position, pid in enumerate(ranking, start=1):
            fused[pid] = fused.get(pid, 0.0) + 1 / (c + position)
    return sorted(fused, key=lambda pid: -fused[pid])


def position(ranking, pid):
    """Rank of pid in the ranking (1 = top); last place if it was not retrieved."""
    return ranking.index(pid) + 1 if pid in ranking else len(ids)


def evaluate(rank, label):
    """Print recall@3 and MRR for one ranking function; return the ranks."""
    ranks = np.array([position(rank(q), pid) for q, pid, _ in EVAL_SET])
    print(f"  {label:<18} recall@3={np.mean(ranks <= 3):.2f}  MRR={np.mean(1 / ranks):.2f}")
    return ranks


print("Retrieval quality on the 12 test questions:")
word_ranks = evaluate(rank_by_words, "words only")
piece_ranks = evaluate(rank_by_pieces, "word pieces only")
hybrid_ranks = evaluate(rank_hybrid, "hybrid (fused)")

print("\nRank of the right passage for the four paraphrased questions:")
print("  words  pieces  hybrid   question")
for (q, pid, kind), w, p, h in zip(EVAL_SET, word_ranks, piece_ranks, hybrid_ranks):
    if kind == "paraphrased":
        print(f"  {w:>5}  {p:>6}  {h:>6}   {q}")
```

Expected output:

```text
Retrieval quality on the 12 test questions:
  words only         recall@3=0.75  MRR=0.72
  word pieces only   recall@3=0.92  MRR=0.81
  hybrid (fused)     recall@3=0.92  MRR=0.79

Rank of the right passage for the four paraphrased questions:
  words  pieces  hybrid   question
     20       2       5   My tent mate is freezing and talking strangely. How do I help?
     20       2       2   Where does our trash go?
      2       6       3   Is cooking in the tent dangerous?
     20       2       2   When can I plug in my phone?
```

Fusion lifts recall@3 from 0.75 to 0.92 and MRR from 0.72 to 0.79. Reciprocal rank fusion needs only the positions, not the scores, which is why it can merge retrievers whose scores are on different scales.

Look at why the second retriever helped, because the reasons are not all good ones. "Phone" and "phones" share almost all their pieces, so the charging passage is found: a real gain, and typical of what word pieces fix (plurals, verb endings, typos). The trash question improved for a weaker reason: its pieces match "goes" and the ending of "rubbish", not the meaning of "trash". And the freezing question now ranks 5, worse than the pieces retriever alone, because the word retriever's unrelated matches on "tent" are fused in. The pieces retriever alone even has the best MRR here (0.81), but on 12 questions a gap of 0.02 means nothing.

So this hybrid is a stand-in. Both retrievers still compare letters, and neither knows that "trash" means "rubbish". In a production system the second retriever would be a learned embedding model, fused with a word-based retriever in exactly the way you just wrote.

</details>
