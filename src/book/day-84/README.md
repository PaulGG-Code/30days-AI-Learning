
# Lesson 84: Connecting pictures and words: contrastive learning

## Two maps of one country

Our explorer carries two maps. One was drawn by a painter, who recorded what each place looks like. The other was written by a traveller, who recorded what people say about each place. Neither map can be laid over the other: they use different marks, and the same valley sits in a different corner of each. What the explorer wants is a single map on which the painting of a valley and the sentence about that valley are pinned at the same spot.

Lesson 83 ended with a question: where does a good vision encoder come from, if nobody can label everything a picture might contain? The published answer is this single map. Train an image encoder and a text encoder together, on pictures paired with the captions people wrote for them, so that a picture and its caption land at the same place. This lesson builds that training in numpy, with hand-written gradients, and then uses the result for search and for classification without a classifier.

## A shared space for two kinds of data

Day 11 introduced embeddings: text turned into vectors, placed so that similar meanings are close together. An image encoder does the same for images. Each of these gives a space of its own, and a vector from one means nothing in the other.

A **shared embedding space** is one space that both encoders write into. An image goes through the image encoder and a sentence goes through the text encoder. Both come out as vectors of the same length, and the training makes one rule true: an image and a sentence that belong together have similar vectors, and an image and a sentence that do not belong together have dissimilar ones. "Similar" is the cosine similarity of Day 11. Every vector is scaled to length 1, and then the dot product of two vectors is their cosine: 1 for the same direction, 0 for unrelated, negative for opposed.

The training data is **matched pairs**: an image and a text known to go together. No class labels are needed, and that is the point. Captions already exist in enormous numbers wherever people have put pictures next to words, and a caption says far more than a label from a fixed list could.

## The pairs and the two encoders

Our pairs are small and artificial, and it is best to say so at once. The images are the 8 by 8 digits of lesson 83. The captions are generated in the file from five templates, with the digit's name filled in and, in three of them, a word for how heavy the strokes are: "bold" if the image has more ink than the median image, "thin" otherwise.

```text
1797 image-caption pairs, vocabulary of 23 words. Three pairs:
   image  360 (64 pixels, ink 18.0)  <->  'the thin digit six'
   image 1773 (64 pixels, ink 19.7)  <->  'a bold six'
   image 1482 (64 pixels, ink 22.3)  <->  'a picture of a six'
```

Real captions are written by people and mention whatever the writer cared about. Ours name the digit every time, which makes this toy much easier than the real problem. Keep that in mind when reading the scores.

Both encoders are as small as an encoder can be: one matrix each. The image encoder multiplies the 64 pixels (plus a constant 1, which acts as a bias) by a matrix to get 16 numbers. The text encoder first turns a caption into a **bag of words**, a vector that counts how often each vocabulary word occurs and ignores their order, and multiplies that by another matrix to get 16 numbers. At full scale the image encoder is a vision transformer (lesson 83) and the text encoder is a transformer over tokens. The loss that connects them is the same as ours.

## The contrastive loss: every image against every caption

Take a batch of pairs: 64 images and their 64 captions. Encode all of them, scale each vector to length 1, and compute the similarity of every image with every caption. That is a 64 by 64 table. The entry in row `i`, column `j` says how well image `i` matches caption `j`. The pairs that belong together sit on the diagonal.

Now read each row as a multiple-choice question: "here is image `i`; which of these 64 captions is its own?" The similarities are the scores, a softmax turns them into probabilities, and the loss is cross-entropy (lesson 54) with the diagonal entry as the right answer: `-log(p[i, i])`. That pushes the right caption's similarity up and the other 63 down. The other captions in the batch are called **negatives**. Nobody had to collect them. They are simply everyone else's captions.

Then read each column the same way: "here is caption `j`; which of these 64 images is its own?" The final loss is the average of the two. It is called symmetric because it asks the question in both directions.

```python
    raw_i, raw_t = x @ p["W_image"], c @ p["W_text"]
    img, txt = unit(raw_i), unit(raw_t)
    logits = img @ txt.T / TEMPERATURE                     # (batch, batch): every image with every caption
    p_rows = softmax(logits, axis=1)                       # each image chooses among the captions
    p_cols = softmax(logits, axis=0)                       # each caption chooses among the images
    diag = np.arange(batch)                                # the right answer for row i is column i
    loss = -0.5 * (np.log(p_rows[diag, diag]).mean() + np.log(p_cols[diag, diag]).mean())
```

One number in that code needs explaining. Cosine similarities lie between -1 and 1. Put through a softmax as they are, the best possible case (1 for the right caption, -1 for all the others) still gives the right caption a probability of only about 10% in a batch of 64. So the similarities are divided by a small number, the **temperature**, before the softmax. This is the temperature of lesson 54 used for sharpening: with 0.1, a similarity gap of 0.5 becomes a gap of 5 in the logits. Ours is fixed at 0.1. Published models usually make it a parameter and learn it with the other weights.

The gradient is short, because the cross-entropy part is the familiar "probabilities minus the right answer", once for the rows and once for the columns:

```python
    d_logits = 0.5 * (p_rows + p_cols - 2 * np.eye(batch)) / batch
    d_img, d_txt = d_logits @ txt / TEMPERATURE, d_logits.T @ img / TEMPERATURE
```

Two more lines carry it back through the scaling to length 1, and the example checks all of it against finite differences before training:

```text
Gradient check: largest relative difference = 2.1e-08
```

## Training, and how to read the loss

```text
Batch of 64: a model that cannot tell the pairs apart scores log(64) = 4.16
   step   1: loss 5.61
   step  50: loss 2.15
   step 400: loss 2.01
```

The first reference point is `log(batch size)`: the loss of a model that spreads its bet evenly over all 64 choices. Ours starts above that, because random similarities divided by 0.1 are confident and wrong. It falls quickly and then stops near 2.0. It does not go towards zero, and it should not.

Here is why. A batch of 64 holds about six other images of the same digit as any given image, and their captions name the same digit. The template of each caption was chosen at random, so nothing in an image says whether its own caption was "a handwritten six" or "a picture of a six". The best any model can do is share its bet among the roughly seven captions that fit, and `log(7)` is about 1.9. A loss near 2.0 means the model has learned nearly everything there was to learn.

Negatives that are in fact correct matches are called **false negatives**. Real data has them too: two photographs of the same beach with nearly the same caption. In a contrastive setting, a loss that stops falling above zero is not by itself a sign of failure. Compare it with what the data allows.

## What training bought: the matrix and retrieval

The example picks ten held-out images, one of each digit, and prints their similarities with their own ten captions:

```text
[[ 0.75 -0.34 -0.09 -0.26  0.19  0.09 -0.17 -0.03 -0.17 -0.04]
 [-0.32  0.62  0.10 -0.33  0.31 -0.17  0.24 -0.30  0.34 -0.27]
 [-0.24  0.16  0.80  0.17 -0.41 -0.25 -0.03 -0.13  0.07 -0.21]
 [-0.51 -0.42 -0.25  0.63 -0.50 -0.09 -0.19  0.24  0.19  0.39]
 [ 0.17  0.13 -0.34 -0.63  0.82 -0.10  0.05  0.12 -0.20 -0.29]
 [-0.08 -0.29  0.08  0.03 -0.16  0.52 -0.18  0.25 -0.09  0.16]
 [ 0.24 -0.14 -0.31 -0.45  0.33  0.02  0.70 -0.36  0.27 -0.17]
 [-0.31 -0.34 -0.23  0.15 -0.11  0.16 -0.15  0.82 -0.14  0.06]
 [-0.32  0.53 -0.19 -0.41  0.45 -0.36  0.33 -0.13  0.33 -0.08]
 [ 0.11 -0.05 -0.15  0.20 -0.36 -0.13 -0.26 -0.02  0.29  0.75]]
mean of the diagonal: before 0.02, after 0.67;  mean off the diagonal: before -0.02, after -0.07
```

Before training the whole table is close to zero. After it, the diagonal stands out. Read row 8, though: this particular eight is more similar to the caption of the one (0.53) than to its own (0.33). The matrix shows the model's mistakes as plainly as its successes. The example's figure shows both tables as coloured grids.

Because images and sentences share one space, search works in both directions with no extra training. **Retrieval** means ranking a collection by similarity to a query and returning the top of the list.

```text
Image -> text: the best of 80 captions names the right digit for 0.980 of held-out images
Text -> image: digit shown by the best image for 'a handwritten zero' ... 'a handwritten nine': [0 1 2 3 4 5 6 7 8 9]
```

From an image, the nearest of all 80 captions that the templates can produce names the right digit 98% of the time. From a sentence, the nearest held-out image shows the right digit for all ten queries. Exercise 3 turns the second direction into a small search engine and checks whether "bold" and "thin" are respected too.

## Zero-shot classification: classes written as sentences

Classification is retrieval with a short list. Write one sentence per class, embed the sentences, and give each image the class whose sentence it is most similar to.

```python
def zero_shot(sentences):
    """Give each held-out image the label whose sentence it is most similar to."""
    return (test_images @ embed_text(params, sentences).T).argmax(axis=1)
```

This is called **zero-shot** classification because the model was given zero labelled examples of the task: no classifier was trained, and the classes are defined when you ask, by writing text.

```text
Zero-shot classification of held-out images (no classifier was trained):
   'a handwritten ...'                          0.982
   'a picture of the handwritten digit ...'     0.975
   'a drawing of the numeral ...'               0.965
   a new task: 'a thin digit' or 'a bold digit' 0.851
   'the digit after ...' (a relation)           0.000   (it answers the digit that was named: 0.982)
```

The first line uses a wording from training and matches the logistic regression of lesson 83 (0.980), which was trained on labels. The second line is a sentence that never occurred in training, built from words that did. The third contains two words, "drawing" and "numeral", that were never in a training caption: their columns in the text encoder still hold their random starting values. Accuracy drops a little and holds, because those words add the same vector to all ten class sentences and cannot favour any of them. The fourth line is a different task altogether, answered by the same model with two new sentences.

Be clear about the limits of the demonstration. Our captions name the digit in every pair, so this is close to supervised training with words in place of class numbers. The real power of the method comes from breadth: a model trained on hundreds of millions of captioned images from the web has met so many things described in so many ways that it can separate classes nobody prepared it for. The mechanism is the same as ours. The breadth of data is what our toy lacks.

## What it does not give

The last line of that output is the measured warning. The class sentences were "the digit after zero" for one, "the digit after one" for two, and so on. The model scored 0.000, and 98% of the time it answered the digit that was named, as if "after" were not there. A bag of words cannot represent a relation. More to the point, the training gave no reason to: the loss only asks the model to pick the right caption out of a batch, and naming the object was enough for that.

Published studies of large contrastive models report the same character at scale, even though their text encoders do see word order:

*   **Relations and word order.** "A dog chasing a cat" and "a cat chasing a dog" get nearly the same vector. The models behave much like bags of words.
*   **Counting.** "Three apples" and "five apples" are barely separated.
*   **Fine detail.** One vector summarises the whole image, so small objects and small print are easily lost.
*   **Text in the image.** A written word can dominate the embedding. A label with the name of something else, stuck on an object, can change the answer.
*   **Dependence on the data.** The model knows what captions tend to mention, with the biases and gaps of the places those captions came from. It is sensitive to wording, which is why practitioners try several phrasings and often average the embeddings of a few. It is weak on specialist images that were rare in its training data.

## Batch size, negatives, and what changes at scale

The negatives come from the batch, so the batch size sets how hard the question is. With four pairs, an image only has to beat three other captions, which are probably about quite different things, and a rough idea of the content is enough. With thousands of pairs, some of the negatives are nearly right, and telling them apart requires the details. Exercise 4 measures this on our data: with small batches the digit is still learned, and the bold or thin distinction suffers.

This is why published contrastive models were trained with very large batches, tens of thousands of pairs at a time, which needs many accelerators working together (lesson 69). A published variation replaces the softmax over the batch with a separate yes-or-no decision for every image-caption pair, which makes the loss depend less on batch size.

The trained encoders are used far beyond classification. The image encoder is a common starting point for the vision encoder of lesson 83. The text encoder is one way of steering the image generators of lesson 46. Both are the standard tool for searching image collections with text.

## Common mistakes, and how to know it works

*   **Forgetting to scale the vectors to length 1.** The model can then lower the loss by making vectors longer instead of better aligned.
*   **Leaving out the temperature.** With cosines between -1 and 1 the softmax stays nearly flat, the loss stays near `log(batch size)`, and learning crawls.
*   **Judging by the loss alone.** We saw a floor at 2.0 that was the data's doing. Measure retrieval on held-out pairs.
*   **Evaluating on training pairs.** Two linear maps can memorise 1,400 pairs. Every number above is for held-out images.
*   **Trusting the similarity as a fact-checker.** A high similarity means "these go together in the way captions go with pictures". It does not mean the sentence is true of the image in every detail.

You know it is working when the loss falls well below `log(batch size)`, the diagonal of a held-out similarity matrix stands out, retrieval works in both directions, and a new wording of the class sentences costs little.

When not to use it: when you have labels and a fixed list of classes, a classifier trained on those labels (or on top of a pre-trained encoder) will usually be more accurate. And when the question is about counting, position, or exact reading, a contrastive embedding is the wrong tool by construction.

## Where this leads

Our explorer now has one map with paintings and sentences pinned to the same places, and a list of what the pins cannot say. Images are not the only thing a language model is asked to take in. Lesson 85 turns to sound: how a wave of air pressure becomes a picture of frequencies over time, how speech in that picture is turned into text, and how text is turned back into sound.

---

*"Pin the painting and the sentence to the same spot often enough, and the map starts answering questions nobody drew on it."*

**End of Lesson 84**

---
