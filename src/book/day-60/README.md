
# Lesson 60: Building a training corpus: collecting, cleaning and deduplicating text

## Provisions for a long journey

Before a long crossing, our explorer spends more days packing than anyone would guess: sorting what was gathered, throwing out what has spoiled, noticing that three of the sacks hold the same grain. None of it is glamorous, and the journey depends on all of it.

A language model's provisions are text. Lesson 59 built the tokeniser that turns text into ids. This lesson is about the text itself: where the enormous collections used for pretraining come from, what questions come attached to collecting them, and the pipeline that turns raw pages into something worth training on. A collection of text prepared for training is called a **corpus** (plural: corpora). We build the whole pipeline at toy scale and print how many documents survive each step.

## Where the text comes from

Pretraining (Lesson 15) needs far more text than anyone could write for the purpose, so it is gathered from what already exists. In general terms, the sources are:

*   **The public web**, collected by a **crawler**: a program that downloads a page, follows its links, and repeats. Some crawls are published for anyone to use; Common Crawl, run by a non-profit, is the best known.
*   **Books and reference works**: public-domain books, encyclopaedias such as Wikipedia, scientific papers.
*   **Code** from public repositories, each of which carries its own licence.
*   **Licensed collections**, obtained by agreement with a publisher, a news organisation or a forum.
*   **Text written for the purpose**, by people or by other models. Lesson 61 looks at the risks of the second kind.

The mixture matters as much as the amount, which is also a subject for Lesson 61. Here the point is simpler: most of this text was not written to be training data, and it arrives in a poor state.

## Whose text is it?

Collecting text raises questions that are not technical, and a builder should know them even though this course cannot answer them. Nothing here is legal advice, and the rules differ from country to country and are still changing.

*   **Copyright.** Most text on the web is under copyright by default. Whether training a model on it without permission is allowed is disputed. Some countries have written specific exceptions for text and data mining, sometimes with a way for rights holders to opt out; elsewhere the question falls under general principles that courts are still applying to this case. Authors and publishers argue that their work is being used without consent or payment. Developers argue that learning patterns from text is different from copying it. Both positions are held seriously.
*   **Consent and expectation.** A person who posted on a forum years ago was writing for other people, not for a model. Lawful is not the same as expected or welcome.
*   **Personal data.** Web pages contain names, addresses, phone numbers and details of private lives. In many places privacy law covers such data even when it is publicly visible.
*   **Robots exclusion.** A site can publish a file called `robots.txt` that says which crawlers may fetch which pages. It is a long-standing convention, now also a published internet standard, and it works only because crawlers choose to obey it. It expresses the site's wishes about crawling; it is not a licence.

What a careful builder does in practice: respect robots exclusion, prefer sources with clear terms, record for every document where it came from, when, and under what licence, and keep the means to remove a source later. That record is called **provenance**, and without it none of the questions above can be answered after the fact.

## The pipeline, and the crawl we will clean

Our worked example is a "crawl" of 40 small web pages, defined in the example file. All of it is invented. It contains what a real crawl contains: articles wrapped in menus, scripts and cookie banners; pages in French, German and Spanish; error pages; the same article served several times; lightly edited copies; and two pages with contact details. The pipeline has eight steps, and here is the whole run in summary:

```text
Raw pages in the crawl:                 40
Boilerplate lines found: ['Accept all cookies', 'Share this page', 'Subscribe to our newsletter']
After extraction and the length filter: 35
Languages detected: {'en': 27, 'fr': 4, 'de': 2, 'es': 2}
After keeping English only:             27
After exact deduplication (SHA-256):    22
After near-duplicate removal (>= 0.5):  12
```

Forty pages in, twelve documents out. That proportion is not an exaggeration for effect: published accounts of web-scale pipelines regularly report discarding the larger part of what was crawled.

## Extracting text and removing boilerplate

A web page is written in HTML, a **markup** language: the text is wrapped in tags that describe structure, alongside program code, styling and navigation. The model should see the article and none of the rest. The standard library's `HTMLParser` walks through a page and calls our methods for each tag and each run of text:

```python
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
```

Dropping whole tags removes the obvious clutter. It does not remove **boilerplate** that sits in ordinary tags: "Share this page", "Accept all cookies". For that we use a fact about boilerplate: it repeats across pages, while content does not.

```python
line_pages = Counter(line for lines in docs for line in set(lines))
boilerplate = {line for line, n in line_pages.items() if n >= 8}
docs = [" ".join(line for line in lines if line not in boilerplate) for lines in docs]
```

A line that appears on eight or more of our forty pages is treated as furniture and deleted. The output above lists the three lines it found, with no list of banned phrases written by hand. After that, pages with fewer than eight words left (empty pages, "404", "Page not found.") are dropped. A page that was all boilerplate disappears at this step, which is the behaviour we want.

Real pages are far messier than ours: broken tags, text assembled by scripts, tables used for layout. Production pipelines use dedicated extraction libraries that also weigh signals such as how much of a block is links. The idea of throwing away structure and repetition is the same.

## Normalising Unicode and whitespace

The same visible text can be stored as different bytes. An accented letter can be one character or a plain letter followed by a combining accent. A space can be an ordinary space or a non-breaking one. The letters "fl" can be a single ligature character. To a tokeniser working on bytes (Lesson 59), each variant is a different input, and to a duplicate detector they are different documents.

**Unicode normalisation** rewrites text into one agreed form. The standard defines several. NFC only unifies the ways of writing the same character. NFKC goes further and also replaces "compatibility" characters, such as ligatures and non-breaking spaces, with their plain equivalents.

```python
def normalise(line):
    line = unicodedata.normalize("NFKC", line)   # one spelling per character: ligatures, odd spaces
    line = "".join(c for c in line if unicodedata.category(c) != "Cf")   # zero-width and friends
    return re.sub(r"\s+", " ", line).strip()
```

The second line removes invisible formatting characters such as the zero-width space, and the third collapses every run of whitespace into one space. NFKC is the aggressive choice: it also turns a superscript two into an ordinary 2, which damages formulas. A common compromise is to train on gently normalised text and use the aggressive form only as the key for detecting duplicates. Collapsing whitespace is likewise right for prose and wrong for source code, where indentation carries meaning.

## Keeping one language

A corpus is usually sorted by language, either to keep one or to control the mixture. **Language identification** is a classification task that needs surprisingly little: the short letter sequences of a language are distinctive. "the" and "ing" mark English, "que" and "les" French, "sch" and "ein" German.

We take a few sentences of each language as a sample, count every **character trigram** (three characters in a row), and score a document by how probable its trigrams are under each language's counts:

```python
def language_scores(text):
    """Average log-probability of the text's trigrams under each language's counts."""
    grams = trigrams(text)
    scores = {}
    for lang, counts in profiles.items():
        total = sum(counts.values())
        scores[lang] = sum(math.log((counts[g] + 0.1) / (total + 0.1 * 5000)) for g in grams) / len(grams)
    return scores
```

This is the counting language model of Lesson 39 with a context of two characters, used as a classifier: the language whose model is least surprised wins. The `0.1` is a pseudo-count, so that a trigram never seen in the sample does not make the probability zero. With two sentences of sample text per language it sorts all 35 pages correctly, as the summary shows.

Real systems use a trained classifier covering a hundred or more languages. The weak points are the same at every scale: very short texts, pages that mix languages, and closely related languages. A language filter also quietly removes dialects and mixed-language writing that the classifier was not trained on, so check a sample of what it rejects.

## Exact duplicates: hashing

The web repeats itself: mirrors, reposts, the same article at three addresses. Duplicates waste training compute, push the model to memorise the repeated text word for word, and can put the same document on both sides of the split between training and validation data.

To find identical documents among billions without comparing them pairwise, compute a **hash** of each: a function that turns any text into a short fixed-size fingerprint, such that identical texts always get the same fingerprint and different texts practically never do. Then keep a set of fingerprints seen so far.

```python
seen, unique = set(), []
for d in docs:
    digest = hashlib.sha256(d.encode("utf-8")).hexdigest()
    if digest not in seen:
        seen.add(digest)
        unique.append(d)
```

Five of 27 documents go. Four were the same articles in different markup. The fifth differed from its original only by a non-breaking space and a ligature, and matched only because normalisation came first. That is why the order of the steps matters: hash the raw pages and none of these five would have been caught, since every copy had different markup around it.

## Near-duplicates: shingles, Jaccard and MinHash

A hash is all or nothing. Add "Updated on 3 May." to an article and its hash changes completely. Catching **near-duplicates** needs a measure of how much two documents overlap, and a way to compute it cheaply.

**Shingles.** Slide a window of three words along the document and collect every window into a set. Two documents that share long stretches of text share most of their shingles.

**Jaccard similarity** of two sets is the size of their overlap divided by the size of their union: `len(a & b) / len(a | b)`. It is 1 for identical sets and 0 for sets with nothing in common.

Computing that for every pair of documents, each with thousands of shingles, is too slow at scale. **MinHash**, invented in the late 1990s for a web search engine, replaces each set by a short **signature**. Take a random hash function, apply it to every shingle in the set, and keep only the smallest value. The reason this works takes one step of thought: over the union of two sets, the shingle with the smallest hash is equally likely to be any of them, and the two sets agree on their minimum exactly when that shingle lies in both. So the chance that two sets have the same minimum equals their Jaccard similarity. Repeat with 128 different hash functions, and the share of positions where two signatures agree is an estimate of the similarity.

```python
def minhash(shingle_set):
    """The signature: for each hash function, the smallest hash value over the set."""
    x = np.array(sorted(shingle_set), dtype=np.int64) % PRIME
    return ((hash_a[:, None] * x[None, :] + hash_b[:, None]) % PRIME).min(axis=1)
```

```text
True Jaccard similarity against the MinHash estimate (share of equal signature entries):
   pair       true   16 hashes   128 hashes   what the second page is
    0 and 12  0.89      0.88        0.86       the first plus one sentence
    1 and 13  0.82      0.88        0.84       the first with one word changed
    5 and 14  0.77      0.81        0.78       one word changed, one sentence added
    9 and 17  0.48      0.56        0.56       two articles joined (this is one)
    6 and 17  0.48      0.44        0.42       two articles joined (the other)
    0 and  1  0.00      0.00        0.00       an unrelated article
```

The estimates track the truth, and they are estimates. Each hash function is one yes-or-no trial, so the typical error is about `sqrt(J * (1 - J) / K)` for true similarity `J` and `K` hash functions: roughly 0.04 with 128 hashes near the middle of the range, and nearly three times that with 16. Look at page 17, two articles joined into one. Its true similarity to each half is 0.48, just under our threshold of 0.5, and the estimate puts one comparison at 0.56. It was removed. Near a threshold, estimation noise decides, and no threshold is right for every case: is a page that quotes half of another a duplicate?

The signature is the same size however long the document is, and that is what makes the method scale. Large pipelines add one more trick, **locality-sensitive hashing**, which groups signatures into buckets so that only documents likely to be similar are ever compared. Exercise 3 builds it.

## Personal data: what a regular expression can and cannot do

The last step looks for personal data with a fixed pattern. A **regular expression**, a compact notation for text patterns, describes the shape of an e-mail address or a phone number, and matches are replaced with a placeholder.

```python
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w-])\+?\d[\d ()-]{7,}\d(?![\w-])")
```

```text
   For questions about the mountain hut, write to Mara at [EMAIL] or call [PHONE] before noon. The hut is open from June to September and has beds for twelve walkers.
   The survey team can be reached at [EMAIL] or [PHONE]. Their map has the catalogue number [PHONE]. Tomas says: write to tomas dot rell at example dot org.
```

Both addresses and both phone numbers are gone. So is a map's catalogue number, which only looked like a phone number: a **false positive**. And "tomas dot rell at example dot org" is untouched, as are the names Mara and Tomas: **false negatives**. A pattern finds data that has a fixed shape. Names, home addresses, and a paragraph that identifies someone by describing them have no shape. Larger pipelines add trained models that recognise names and places (Lesson 10's named entity recognition), and still miss some. Scrubbing reduces the amount of personal data in a corpus. It does not make a corpus free of it, and nobody should claim that it does.

## Common mistakes, and how to know it is working

*   **Deduplicating before cleaning.** Raw pages differ in markup even when the article is identical. Extract and normalise first.
*   **Never reading the output.** Counts tell you how much was removed, not whether it was the right material. At every step, read a random sample of what was kept and of what was thrown away.
*   **Filters that fail silently on a minority.** A language filter, a length filter and a boilerplate rule each remove some good text. Short poems, dialects and pages from small sites go first.
*   **Deduplicating only within one source.** The same text turns up in the crawl, the book collection and the forum dump. Deduplicate across everything, and across the split between training and evaluation data.

You know the pipeline is working when the counts at each step are plausible and stable from run to run, when samples of rejected documents are overwhelmingly ones you would have rejected by hand, and when a model trained on the result stops reproducing banners and licence texts.

What changes at scale is engineering, not ideas. Each step runs in parallel over many machines, fingerprints live in structures built for billions of entries, and every decision is logged with the document's provenance so that it can be audited or undone. When not to build this: for fine-tuning on a few thousand examples you wrote or checked yourself, reading them is better than any pipeline.

## Where this leads

Our explorer's sacks now hold one copy of everything, in one language, with the wrapping removed. Clean is not the same as good. Lesson 61 asks which of the remaining documents are worth learning from, how the sources should be mixed, and how text the model will later be tested on can leak into its training data.

---

*"Half the work of a long journey is deciding what not to carry."*

**End of Lesson 60**

---
