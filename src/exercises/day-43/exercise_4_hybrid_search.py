"""
Lesson 43, Exercise 4: Hybrid search with reciprocal rank fusion

The lesson's word-based retriever fails on questions whose words differ from
the handbook's. Here you add a second retriever that compares pieces of
words (character n-grams), then fuse the two rankings into one.

The script runs as it is, but all three rows show the same numbers until you
complete the two TODOs.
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
# TODO 1: replace the placeholder with
#         make_ranker(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))
rank_by_pieces = rank_by_words   # placeholder: just the word retriever again


def rank_hybrid(question, c=60):
    """Reciprocal rank fusion: add up 1 / (c + rank) over both rankings."""
    # TODO 2: get the ranking from each of the two retrievers. For every passage
    #         in a ranking, add 1 / (c + position) to that passage's fused score
    #         (position 1 is the top). Return the passage ids sorted by fused
    #         score, highest first.
    return rank_by_words(question)   # placeholder: ignores the second retriever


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
