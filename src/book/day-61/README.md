
# Lesson 61: Data quality at scale: filtering, mixing and contamination

## Sorting the harvest

Our explorer has returned to a harbour town with sacks of cleaned grain: one copy of everything, the husks removed. A miller looks at it and is not impressed. Some of it is fine, some is dust, and one sack, on inspection, is last year's flour that somebody ground and poured back in.

Lesson 60 made the corpus clean: text extracted, normalised, deduplicated. This lesson asks the harder question of whether it is good, and it has four parts. Which documents are worth learning from, and how can that be decided for billions of them? In what proportions should the sources be mixed? What happens when the text was written by a model? And how do you know that the questions you will later test the model on are not already in its training data? All four are demonstrated on small invented documents about that harbour town, in two example files.

## Cheap rules first: length, symbols, repetition

At the scale of a web crawl nobody reads the documents, so quality has to be estimated by a program, and the first programs are very simple. Three rules catch a surprising share of the rubbish:

```python
def rule_flags(text):
    """Return the names of the cheap rules this text breaks (an empty list means it passes)."""
    words = text.lower().split()
    flags = []
    if len(words) < 5:
        flags.append("short")
    symbols = sum(not (c.isalpha() or c.isspace()) for c in text) / len(text)
    if symbols > 0.25:                              # more than a quarter digits and punctuation
        flags.append("symbols")
    if len(words) >= 5 and len(set(words)) / len(words) < 0.5:   # each word used twice or more
        flags.append("repeats")
    return flags
```

**Length**: a document of three words teaches nothing. **Symbol ratio**: text that is mostly digits and punctuation is usually a table, a tracking link or an advert. **Repetition**: if the average word is used more than twice in a short text, it is probably keyword spam or a template.

These rules are cheap, easy to explain and easy to audit, which is why published pipelines still start with them. They are also blunt. Each threshold is a guess, and each rule has innocent victims.

## A language model as a quality score

The rules look at surface counts. A finer instrument is a small language model. Lesson 39 built one by counting and introduced **perplexity**: `exp` of the average surprise per token, which reads as "the model was as unsure as if choosing between this many equally likely options". Train a model on text you trust, and the perplexity it assigns to a new document measures how unlike that text the document is.

Our model is the simplest that works: a character **trigram** model, which predicts each character from the two before it, trained by counting on 1,115 characters of clean reference prose.

```python
def perplexity(text):
    """exp(average surprise per character). Low = looks like the reference prose."""
    logp = [math.log((tri_counts[g] + PSEUDO) / (ctx_counts[g[:2]] + PSEUDO * ALPHABET)) for g in grams(text)]
    return math.exp(-sum(logp) / len(logp))
```

Sixteen documents, each labelled by hand as one a careful reader would keep ("good") or throw away ("bad"), are ranked by this score:

```text
Documents ranked by perplexity under the character model (low = most like clean prose):
   perplexity  reader  rules broken      start of the text
        7.0    bad     repeats           the best place to stay the best place to sta
       18.6    good    -                 A good map shows not only where the roads ar
       19.0    good    -                 The ferry leaves at seven and takes about an
       19.4    good    -                 She had never seen the sea before, and for a
       21.3    good    -                 Bread made with a little rye keeps longer th
       28.8    good    -                 Och aye, the wee burn runs doon tae the loch
       45.8    good    -                 Recipe: mix 500 g flour, 10 g salt and 350 m
       49.8    bad     repeats           best boots cheap boots buy boots best boots
       54.1    bad     short             ok thx
       74.7    good    -                 def mean(values):     total = 0     for v in
       91.4    bad     -                 Home Login Register Cart Help Contact Sitema
       92.5    bad     -                 cafÃ© crÃ¨me brÃ»lÃ©e â€“ dÃ©jÃ  vu â€“ naÃ¯
      100.1    bad     symbols           0.31 0.87 0.12 0.55 0.90 0.04 0.66 0.71 0.23
      100.8    bad     symbols           >>> $$$ WIN!!! *** click >>> www.x.example/?
      102.1    bad     -                 xkq zvw pljh qqrt mnbv wzx kjhg ptyx vvbn qw
      103.3    good    short             Stop. Look. Listen.
```

Read it from the middle. Four pieces of ordinary prose score around 20. Random letters, a table of numbers, an advert full of symbols, a site menu, and text damaged by a wrong character encoding all score above 90. The model has never seen any of these documents, and it separates plain prose from rubbish using nothing but letter statistics.

Now read the edges, because that is where filters do damage.

*   **The lowest perplexity of all belongs to a bad document**: the same phrase six times over. Repetitive text is extremely predictable. Low perplexity means "predictable", not "good", which is why a perplexity filter is paired with a repetition check, or cuts both ends of the range.
*   **A recipe, a small function and "Stop. Look. Listen." score like rubbish.** They are good text that does not resemble the reference prose. A quality score defines quality as "similar to what the scoring model was trained on".
*   **A sentence in Scots scores 28.8**, the worst of the prose and just under the threshold of 30 used below. Move the threshold a little and a whole way of writing disappears from the corpus.

The example then compares three filters against the hand labels:

```text
Three filters against the reader's labels (perplexity filter rejects above 30):
   filter                      bad docs removed   good docs removed
   rules only                       5 of 8             1 of 8
   perplexity only                  7 of 8             3 of 8
   rules or perplexity              8 of 8             3 of 8
```

The rules alone miss three bad documents. Perplexity alone misses the repeated phrase and removes three good documents. Together they remove all the bad ones, and still remove three of the eight good ones. That is the honest shape of the problem: every filter trades rubbish removed against good text lost, and the good text lost is not random. It is the unusual, the technical and the non-standard.

Large pipelines use the same idea with stronger tools: a small neural language model's perplexity, or a classifier trained on examples of pages people judged good and bad. They also apply different filters to different kinds of data, since no sensible score judges code by its resemblance to prose. Thresholds are set by reading samples at each score level, never by picking a round number.

## Toxicity and safety filtering, and its side effects

Raw web text contains abuse, hate, sexual content and worse, and builders usually remove or reduce some of it before training. The tools are the two already seen: lists of words, and classifiers that score a document for a category.

The side effects are well documented in published audits and should be expected:

*   **Word lists remove the wrong people.** A list of offensive terms also deletes medical text, discussion of discrimination by those who experience it, and communities that use reclaimed words about themselves. Published studies of such filters have found that they remove text by and about minority groups at a higher rate.
*   **Classifiers inherit bias.** Published studies have found toxicity classifiers scoring text in some dialects as more toxic than text with the same meaning in the standard variety.
*   **A model that has never seen harmful text cannot recognise it.** An assistant that must refuse, moderate or explain needs some knowledge of what it is refusing.

So filtering is a choice with costs on both sides, not a cleaning step with a right answer. Sensible practice is to filter by category and severity instead of one blunt score, to measure what the filter removes by reading samples from each group affected, and to remember that much of an assistant's safe behaviour is taught later, in fine-tuning, and not by pretending the world's text is clean.

## The mixture: how much of each source

A corpus is assembled from sources of very different sizes: a huge web crawl, a smaller body of code, a small amount of dialogue, a very small amount of carefully edited reference text. The **data mixture** is the share of training that comes from each, and it shapes the model as much as any filter. More code makes a better programmer; more dialogue makes a more natural conversationalist; the reference text is tiny and valuable.

In practice each training example is drawn by first picking a source at random according to a list of **sampling weights**, then taking the next example from that source. The weights need not match the sizes. The example compares three choices for four invented sources and a training run of 20 million tokens:

```text
Four sources (10,000,000 tokens) and a training run of 20,000,000 tokens:
   in proportion to size
      web prose   80.0% of every batch   read   2.0 times
      code        15.0% of every batch   read   2.0 times
      dialogue     4.0% of every batch   read   2.0 times
      reference    1.0% of every batch   read   2.0 times
   in proportion to size ** 0.5 (softened)
      web prose   56.5% of every batch   read   1.4 times
      code        24.5% of every batch   read   3.3 times
      dialogue    12.6% of every batch   read   6.3 times
      reference    6.3% of every batch   read  12.6 times
   chosen by hand: 50 / 20 / 25 / 5
      web prose   50.0% of every batch   read   1.2 times
      code        20.0% of every batch   read   2.7 times
      dialogue    25.0% of every batch   read  12.5 times
      reference    5.0% of every batch   read  10.0 times
```

Sampling in proportion to size gives the small sources almost no voice: dialogue is 4% of what the model reads. Raising the sizes to a power below 1 before normalising is a common way to soften that: large sources still dominate, less overwhelmingly. Or the weights are simply set by hand to suit the model's purpose.

The right-hand column is the one to watch. Upweighting a small source means reading it again and again. Read a small source a dozen times and the model is at risk of memorising it instead of learning from it (Lesson 5's overfitting, in one corner of the data). There is no formula for the right mixture. It is found by training models on different mixtures and evaluating them (Lesson 58), which makes it one of the most expensive decisions in the whole process.

## Synthetic data: a model fed its own output

**Synthetic data** is text written by a model. It is useful: a strong model can write practice problems, translate, rephrase, or produce examples of a rare kind. It is also, increasingly, unavoidable, because a growing share of new text on the web is written by models.

The risk is easiest to see in miniature. The second example file takes a human-written text of 409 tokens, fits a word-bigram model to it (Lesson 39: each word predicted from the one before), and has the model write a new text of the same length. Then a new model is fitted to that text only, and so on for twelve generations.

```python
    for generation in range(1, N_GENERATIONS + 1):
        model = fit_bigram(data)                               # train on the current data
        written = sample(model, len(real), rng)                # the model writes a new text
        rows.append((len(set(written)), entropy_bits(written)))
        data = real + written if keep_real else written        # what the NEXT model trains on
```

We measure the number of distinct words in each text and the **entropy** (Lesson 54) of its word distribution in bits: the average amount of choice each word carries, high when many words are used about equally and low when a few words dominate.

```text
Human text: 409 tokens, 203 distinct, entropy 6.71 bits per word.
148 of the distinct words occur exactly once.

Distinct words (and entropy in bits) in the text written by each generation's model:
   generation   synthetic only    human text kept
        0         203  (6.71)       203  (6.71)
        1         134  (6.29)       134  (6.29)
        2         108  (6.07)       137  (6.34)
        4          74  (5.59)       137  (6.21)
        8          49  (5.04)       131  (6.12)
       12          40  (4.80)       128  (6.26)

Generation 12, synthetic only, first 30 tokens:
   some say it will rain arrives too , and smells of soup . some cream if the recipe , because he has no piano tuner , and smells of soup
```

With synthetic data only, the vocabulary falls from 203 words to 40 and keeps falling. The mechanism is simple and one-directional. Of the 203 distinct words, 148 occur once. Each time a model writes a finite text, some rare words are not drawn, by chance. The next model has never seen them and gives them probability zero. Nothing can bring them back. The sample at the bottom is still grammatical in a local way and is going round in circles: soup, cream, the recipe.

Published research calls this **model collapse**: models trained repeatedly on model output lose the rare parts of the distribution first, then drift. Our toy shows only one of its causes, sampling error, and a bigram model is nothing like a large neural network. The direction of the effect is the same.

The right-hand column is the remedy. When the human text stays in every generation's training data, the writing stays at about 130 distinct words and does not decay. Practical conclusions: keep real data in the mix, know which of your data is synthetic (provenance again, Lesson 60), filter synthetic data for quality and variety, and measure diversity as well as correctness.

## Benchmark contamination

A model is judged on **benchmarks**: fixed sets of test questions (Lesson 44). The score means something only if the model has not seen the questions. But benchmarks are published on the web, discussed in forums and copied into study notes, and the web is the training data. **Contamination** is test material leaking into training data. A contaminated score measures memory, and looks exactly like skill.

The basic detector matches word **n-grams**: runs of `n` consecutive words. For each test question, compute the share of its 5-grams that occur anywhere in the training documents.

```python
def ngrams(text, n=5):
    words = re.findall(r"[a-z0-9']+", text.lower())            # ignore case and punctuation
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
```

```text
Share of each test question's word 5-grams that also occur in the training documents:
     0%  looks clean   How many ships did the schoolteacher count from the point
   100%  CONTAMINATED  Which instrument did the ferry captain's grandfather carry
   100%  CONTAMINATED  Why does the cook at the inn laugh when travellers ask for
     0%  looks clean   What trade does the innkeeper wrongly believe the stranger
    23%  looks clean   At what time of day do the fishermen say that the wind ove
```

Two of five questions are found in the training documents: one inside a page of quiz answers, one in study notes with different capitals and punctuation, which is why the text is normalised first. The fourth question is also in the training data, as a paraphrase ("what job the innkeeper mistakenly thinks the newcomer off the final boat has"), and scores 0%. The fifth shares only a common opening phrase and is correctly left alone.

So n-gram matching finds verbatim leaks and misses rewordings and translations. It also needs access to the training data, which outsiders do not have. Other defences in published use: benchmarks embed a unique marker string in their files so that copies can be found and excluded; some test sets are kept private; and questions written after a model's training data was collected cannot have leaked into it. At real scale the n-grams are longer, often ten words or more, to avoid matching common phrases, and the training-side n-grams are held in compact lookup structures. When you build your own evaluation set, run this check against your own training data before you trust a single number.

## Documenting a dataset: the datasheet

Every decision in this lesson and the last one changes what the model will be, and none of them is visible in the finished corpus. A **datasheet** is the written record, an idea proposed in the research literature under the name "datasheets for datasets", by analogy with the sheet that accompanies an electronic component. It answers, in plain language:

*   **Motivation**: why the dataset was made, and by whom.
*   **Composition**: what is in it, how much of each source and language, what is known to be missing.
*   **Collection**: where the text came from, when, and under what terms.
*   **Processing**: every filter, its threshold, and how much it removed.
*   **Uses**: what the dataset is suitable for and what it should not be used for.
*   **Maintenance**: who to contact, and how removals are handled.

Writing a line such as "the perplexity filter removed a third of the documents, including most recipes" is uncomfortable. It is also the only way the next person learns why the model cannot cook.

## Common mistakes, and how to know it is working

*   **Trusting a score without reading the text.** For every filter, read a sample of what it removed and a sample just on each side of the threshold.
*   **One filter for all sources.** Prose rules applied to code, tables or poetry remove the best of them.
*   **Filtering only the high-perplexity end.** The most predictable text is often repetition and templates.
*   **Upweighting a small source without counting passes.** Check how many times each source will be read.
*   **Checking contamination after reporting the score.** Check before, and across every source.

You know quality work is paying off when a model trained on the filtered data beats one trained on the unfiltered data on held-out evaluations, at equal training cost; when the removed samples are ones you would have removed by hand; and when the datasheet can say what was lost. Sometimes filtering does not pay off: with plenty of clean, trusted data, or a small fine-tuning set you have read yourself, leave it alone. Aggressive filtering of data that is already good only makes it narrower.

## Where this leads

Our explorer's grain is sorted, the mixture is chosen and the old flour has been found and labelled. What remains is to get it to the mill at the right pace. Lesson 62 turns token ids into training batches: windows, shifted targets, shuffling data too large to hold in memory, and loaders that can stop and resume without losing their place.

---

*"What a model becomes is decided twice: by what it is shown, and by what was quietly taken out."*

**End of Lesson 61**

---
