"""
Lesson 60: From a messy crawl to a clean corpus

A small "crawl" of 40 web pages, defined below, goes through the steps every
pretraining corpus goes through, with the number of documents printed after each:

  extract text from markup -> normalise -> drop boilerplate lines -> drop tiny pages
  -> keep one language -> exact duplicates (hash) -> near-duplicates (MinHash)
  -> scrub e-mail addresses and phone numbers

Standard library and numpy only. All pages, names, addresses and numbers are invented.
"""
import hashlib
import html
import math
import re
import unicodedata
import zlib
from collections import Counter
from html.parser import HTMLParser

import numpy as np

# --- The crawl: 40 raw pages ----------------------------------------------------------------
EN = [
    "A glacier is a river of ice. It forms where more snow falls in winter than melts in summer, and the weight of the snow presses the lower layers into ice that slowly flows downhill.",
    "Sourdough bread needs only flour, water and salt. Wild yeast in the starter makes the dough rise, and a long, slow rise gives the loaf its sour taste and its open crumb.",
    "Honey bees tell each other where the flowers are by dancing. The angle of the dance gives the direction relative to the sun, and the length of the dance gives the distance.",
    "A compass needle points to the magnetic pole, which is not the same place as the geographic pole. The difference between the two directions is called declination, and it changes from place to place.",
    "Tea and coffee both contain caffeine, but tea leaves also contain a substance that slows its effect. That is why many people find that tea wakes them more gently than coffee does.",
    "The bridge over the gorge was built in three summers. Workers carried the cables across by hand, and the first person to cross was the baker, who had flour to deliver to the far village.",
    "Rivers carry sand and gravel from the mountains to the sea. Where the water slows down it drops what it carries, and over thousands of years this builds a flat and fertile plain.",
    "To read a map, first find north, then find two things you can see around you. Where the lines to those two things cross on the map is where you are standing.",
    "A lighthouse keeper had to trim the wick, wind the clockwork and polish the lens every day. When electric lamps arrived, most keepers lost their work within a few years.",
    "Salt was once so valuable that it was carried across deserts by caravan and traded for gold. Towns grew rich where the salt roads crossed, and some still carry salt in their names.",
    "For questions about the mountain hut, write to Mara at mara.velt@example.org or call 202-555-0142 before noon. The hut is open from June to September and has beds for twelve walkers.",
    "The survey team can be reached at survey-team@example.org or +1 202 555 0171. Their map has the catalogue number 4471-2290-0031. Tomas says: write to tomas dot rell at example dot org.",
]
OTHER = [
    "Le glacier descend lentement dans la vallée. Chaque été, la glace fond un peu plus, et les habitants du village regardent la montagne changer d'année en année.",
    "Pour faire du pain, il faut de la farine, de l'eau, du sel et beaucoup de patience. Le boulanger se lève avant le soleil pour que le pain soit prêt le matin.",
    "La rivière traverse la ville et passe sous sept ponts. Le plus vieux pont est en pierre et il est fermé aux voitures depuis longtemps.",
    "Der Gletscher fließt langsam ins Tal. Jeden Sommer schmilzt das Eis ein wenig mehr, und die Leute im Dorf sehen, wie sich der Berg von Jahr zu Jahr verändert.",
    "Die Brücke über den Fluss wurde in drei Jahren gebaut. Der Bäcker war der erste, der mit seinem Mehl auf die andere Seite ging.",
    "El glaciar baja lentamente hacia el valle. Cada verano el hielo se derrite un poco más, y la gente del pueblo ve cómo cambia la montaña de año en año.",
    "Para hacer pan se necesita harina, agua, sal y mucha paciencia. El panadero se levanta antes que el sol para que el pan esté listo por la mañana.",
]
JUNK = ["", "404", "Page not found.", "Loading…", "Menu"]


def page(body, variant=0):
    """Wrap text in the kind of markup a real page has: scripts, styles, menus, footers."""
    chrome = ["<div>Share this page</div><div>Subscribe to our newsletter</div>",
              "<div>Accept all cookies</div><div>Share this page</div>"][variant % 2]
    paras = "".join(f"<p>{html.escape(s)}</p>" for s in body.split("  ") if s)
    return (f"<html><head><title>Trail notes</title><style>p {{margin: {variant}px}}</style>"
            f"<script>track('visit {variant}');</script></head><body><nav>Home | About | Login</nav>"
            f"{paras}{chrome}<footer>Copyright Trail Notes</footer></body></html>")


raw_pages = [page(t, i) for i, t in enumerate(EN + OTHER + JUNK)]            # 24 pages
# The same articles again, as other sites or other visits would serve them:
raw_pages += [page(EN[i], 7) for i in (0, 1, 4, 6)]                          # same text, new markup
raw_pages += [page(EN[2].replace("Honey bees", "Honey bees").replace("flowers", "ﬂowers"), 3)]
raw_pages += [page(EN[0] + " Updated on 3 May.", 1), page(EN[1].replace("only", "just"), 2),
              page(EN[5].replace("three", "four") + " Read more below.", 5),
              page("Posted by admin. " + EN[7], 4), page(EN[8].replace(" every day", ""), 6),
              page(EN[9] + " " + EN[6], 9), page(OTHER[0] + " Mis à jour hier.", 8),
              page(EN[3].replace("needle", "needle always"), 0),
              page(EN[4].replace("many people", "many"), 3), page(EN[10].replace("twelve", "ten"), 2),
              page(EN[6] + "  Photo: the delta from above.", 1)]
print(f"Raw pages in the crawl:                 {len(raw_pages)}")


# --- 1. Extract the text from the markup ---------------------------------------------------------
class TextExtractor(HTMLParser):
    """Keep the text of paragraphs and divs; skip scripts, styles, menus and footers."""
    SKIP = {"script", "style", "nav", "footer", "head"}

    def __init__(self):
        super().__init__()
        self.lines, self.skipping = [], 0

    def handle_starttag(self, tag, attrs):
        self.skipping += tag in self.SKIP

    def handle_endtag(self, tag):
        self.skipping -= tag in self.SKIP

    def handle_data(self, data):                 # entities such as &amp; arrive already decoded
        if not self.skipping and data.strip():
            self.lines.append(data)


def extract(raw):
    parser = TextExtractor()
    parser.feed(raw)
    return parser.lines                          # one string per block of text


# --- 2. Normalise Unicode and whitespace ------------------------------------------------------------
def normalise(line):
    line = unicodedata.normalize("NFKC", line)   # one spelling per character: ligatures, odd spaces
    line = "".join(c for c in line if unicodedata.category(c) != "Cf")   # zero-width and friends
    return re.sub(r"\s+", " ", line).strip()


docs = [[normalise(line) for line in extract(raw)] for raw in raw_pages]

# --- 3. Boilerplate: a line that appears on many pages is not content -----------------------------------
line_pages = Counter(line for lines in docs for line in set(lines))
boilerplate = {line for line, n in line_pages.items() if n >= 8}
docs = [" ".join(line for line in lines if line not in boilerplate) for lines in docs]
print(f"Boilerplate lines found: {sorted(boilerplate)}")

# --- 4. Drop pages with almost nothing on them ---------------------------------------------------------
docs = [d for d in docs if len(d.split()) >= 8]
print(f"After extraction and the length filter: {len(docs)}")

# --- 5. Language identification by character trigrams ---------------------------------------------------
SEED = {
    "en": "the weather was cold and the travellers were tired when they reached the town. they asked for a room and something to eat, and the owner of the house said that there was enough for everyone who had come with them that night",
    "fr": "le temps était froid et les voyageurs étaient fatigués quand ils sont arrivés dans la ville. ils ont demandé une chambre et quelque chose à manger, et le patron a dit qu'il y en avait assez pour tous ceux qui étaient venus avec eux cette nuit",
    "de": "das wetter war kalt und die reisenden waren müde, als sie die stadt erreichten. sie fragten nach einem zimmer und etwas zu essen, und der wirt sagte, dass es genug für alle gab, die in dieser nacht mit ihnen gekommen waren",
    "es": "el tiempo era frío y los viajeros estaban cansados cuando llegaron a la ciudad. pidieron una habitación y algo de comer, y el dueño dijo que había suficiente para todos los que habían venido con ellos aquella noche",
}


def trigrams(text):
    text = " " + re.sub(r"[^\w]+", " ", text.lower()) + " "
    return [text[i:i + 3] for i in range(len(text) - 2)]


profiles = {lang: Counter(trigrams(seed)) for lang, seed in SEED.items()}


def language_scores(text):
    """Average log-probability of the text's trigrams under each language's counts."""
    grams = trigrams(text)
    scores = {}
    for lang, counts in profiles.items():
        total = sum(counts.values())
        scores[lang] = sum(math.log((counts[g] + 0.1) / (total + 0.1 * 5000)) for g in grams) / len(grams)
    return scores


languages = [max(language_scores(d), key=language_scores(d).get) for d in docs]
print(f"Languages detected: {dict(Counter(languages))}")
docs = [d for d, lang in zip(docs, languages) if lang == "en"]
print(f"After keeping English only:             {len(docs)}")

# --- 6. Exact duplicates: hash the text, keep the first of each ------------------------------------------
seen, unique = set(), []
for d in docs:
    digest = hashlib.sha256(d.encode("utf-8")).hexdigest()
    if digest not in seen:
        seen.add(digest)
        unique.append(d)
docs = unique
print(f"After exact deduplication (SHA-256):    {len(docs)}")

# --- 7. Near-duplicates: shingles, Jaccard similarity and MinHash -------------------------------------------
def shingles(text, k=3):
    """The set of all runs of k consecutive words, each reduced to a 32-bit number."""
    words = re.findall(r"\w+", text.lower())
    return {zlib.crc32(" ".join(words[i:i + k]).encode("utf-8")) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b)


N_HASHES, PRIME = 128, 2147483647
rng = np.random.default_rng(0)
hash_a = rng.integers(1, PRIME, N_HASHES, dtype=np.int64)    # 128 random hash functions:
hash_b = rng.integers(0, PRIME, N_HASHES, dtype=np.int64)    # h(x) = (a * x + b) mod PRIME


def minhash(shingle_set):
    """The signature: for each hash function, the smallest hash value over the set."""
    x = np.array(sorted(shingle_set), dtype=np.int64) % PRIME
    return ((hash_a[:, None] * x[None, :] + hash_b[:, None]) % PRIME).min(axis=1)


sets = [shingles(d) for d in docs]
signatures = np.array([minhash(s) for s in sets])
print("\nTrue Jaccard similarity against the MinHash estimate (share of equal signature entries):")
print("   pair       true   16 hashes   128 hashes   what the second page is")
PAIRS = [(0, 12, "the first plus one sentence"), (1, 13, "the first with one word changed"),
         (5, 14, "one word changed, one sentence added"), (9, 17, "two articles joined (this is one)"),
         (6, 17, "two articles joined (the other)"), (0, 1, "an unrelated article")]
for i, j, what in PAIRS:
    est16 = (signatures[i, :16] == signatures[j, :16]).mean()
    est128 = (signatures[i] == signatures[j]).mean()
    print(f"   {i:>2} and {j:>2}  {jaccard(sets[i], sets[j]):.2f}      {est16:.2f}        {est128:.2f}       {what}")

kept = []
for i in range(len(docs)):                       # keep a page unless it resembles one already kept
    if all((signatures[i] == signatures[j]).mean() < 0.5 for j in kept):
        kept.append(i)
docs = [docs[i] for i in kept]
print(f"After near-duplicate removal (>= 0.5):  {len(docs)}")

# --- 8. Personal data patterns ---------------------------------------------------------------------------
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w-])\+?\d[\d ()-]{7,}\d(?![\w-])")


def scrub(text):
    text, n_email = EMAIL.subn("[EMAIL]", text)
    text, n_phone = PHONE.subn("[PHONE]", text)
    return text, n_email, n_phone


scrubbed = [scrub(d) for d in docs]
print(f"\nScrubbed {sum(s[1] for s in scrubbed)} e-mail addresses and {sum(s[2] for s in scrubbed)} phone numbers. The two pages that changed:")
for text, n_email, n_phone in scrubbed:
    if n_email + n_phone:
        print("   " + text)
docs = [s[0] for s in scrubbed]
print(f"\nFinal corpus: {len(docs)} documents, {sum(len(d.split()) for d in docs)} words.")
