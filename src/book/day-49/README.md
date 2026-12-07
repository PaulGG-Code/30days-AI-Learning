
# Lesson 49: Recommender systems: predicting what someone will like

## The innkeeper who remembers

At a mountain inn, our explorer watches the innkeeper at work. A traveller arrives, and before they have sat down the innkeeper has said: "You liked the ridge walk last year. People who like that one usually love the lake path. Skip the gorge." The innkeeper knows nothing about geology. They remember who liked what, and they notice which tastes travel together.

A **recommender system** does the same job at a scale no innkeeper could manage: given what many people have liked, predict what one person will like next. This lesson builds one from nothing in numpy, compares it with simpler methods, and then looks hard at the problems that a good test score does not show.

## The ratings matrix, and why it is mostly empty

The data is a table with one row per user and one column per item. The cell holds the rating that user gave that item, if they gave one. This is the **user-item matrix** (or ratings matrix).

Its defining feature is **sparsity**: almost every cell is empty, because nobody has seen more than a tiny share of what exists. In a large real catalogue it is common for fewer than one cell in a hundred to be filled. Empty does not mean "disliked". It means "unknown", and the whole task is to fill in those unknowns well enough to pick out the few items worth showing.

Unlike the tables of Day 3, there are no feature columns here. We know nothing about a user except their ratings, and nothing about a film except who rated it. Methods that work from this alone are called **collaborative filtering**: the users, in effect, filter for each other.

## The data for this lesson

The data is **synthetic**: generated inside the example file, not collected from real people. There are 60 users and 40 invented films in four genres (space, mystery, comedy, nature). Each user is given hidden taste numbers: one favourite genre, one disliked genre, and mild feelings about the rest. Each film has a hidden quality. A rating is the sum of those, plus noise, rounded to 1 to 5 stars. The model never sees the tastes or the genres; it sees only ratings.

Why invent data? Because we then know the pattern that is there to be found, and can check whether a method found it. Our matrix is also much fuller than a real one, so that the example runs in a moment:

```text
60 users x 40 films = 2400 possible ratings, 1019 observed (42%). The rest are unknown.
Corner of the ratings matrix (rows = users, columns = films, . = not rated):
   . . . . 2 . . 3 3 . 4 4 . . 4 . . 4 . .
   . 4 . 2 . 4 . 3 . . . . . 2 2 . 1 3 . 3
   . . . . 2 1 . 2 3 . 3 3 . 2 4 . . . 2 .
```

As always (Day 5), we hold some data back. Here the test set is not a set of rows: it is 20% of the observed cells, hidden during training. We score each method by its **RMSE** (root mean squared error, Day 5) on those hidden ratings, in stars.

## Baselines: the global mean and popularity

Two predictions need no cleverness. The **global mean** predicts the same number, the average of all training ratings, for every cell. The **item mean** predicts each film's own average rating: the same for every user, higher for films people tend to like. Recommending by item mean is the **popularity baseline**, the "bestseller list".

```python
global_mean = ratings[train_mask].mean()
n_ratings = train_mask.sum(axis=0)                                  # ratings per film
item_mean = (ratings * train_mask).sum(axis=0) / np.maximum(n_ratings, 1)
item_mean[n_ratings == 0] = global_mean          # a film nobody rated: fall back
```

Popularity is a stronger opponent than it looks. It needs no personal data, it works for a brand-new user, and in practice it is often hard to beat by a wide margin. Always measure it first.

## Collaborative filtering: similar films, similar people

The innkeeper's method, written down. To predict how a user will rate a film, look at the films they have already rated, find the ones most **similar** to the target, and combine their ratings.

Similar how? Each film is a column of the matrix: a list of 60 numbers, one per user. Two films are similar if the same users tend to rate both high or both low. We measure that with **cosine similarity**, which Day 11 used to compare word vectors: the cosine of the angle between two lists of numbers, 1 when they point the same way, 0 when unrelated, negative when opposed. One preparation step matters. Some users give five stars freely and some never do, so we first subtract each user's own average from their ratings, and write 0 where there is no rating.

```python
user_mean = (ratings * train_mask).sum(axis=1) / np.maximum(train_mask.sum(axis=1), 1)
centred = np.where(train_mask, ratings - user_mean[:, None], 0.0)   # 0 = no information
norms = np.linalg.norm(centred, axis=0)
similarity = centred.T @ centred / (np.outer(norms, norms) + 1e-9)  # cosine, 40 x 40
```

The prediction is the user's own average, plus a similarity-weighted average of how far above or below that average they rated the ten most similar films. This is **item-based** collaborative filtering ("people who liked this also liked"). Comparing rows instead of columns gives the **user-based** version ("people like you liked"), which is exercise 3.

## Matrix factorisation

Collaborative filtering compares raw columns. **Matrix factorisation** asks for something more compact: describe every user by a short list of numbers, every film by a list of the same length, and make the rating come out of combining the two.

Concretely, each user gets a vector of `K` numbers and each film gets a vector of `K` numbers. The predicted rating is the global mean plus the dot product of the two (multiply matching entries, then add up). If one position in the vectors came to mean "space films", a user with a large number there and a film with a large number there would produce a high prediction. Nobody tells the model what the positions should mean. It starts from small random numbers and learns them. The name comes from the result: a 60 by `K` table of user vectors times a `K` by 40 table of film vectors reproduces, approximately, the 60 by 40 ratings matrix.

Training is the gradient descent of Day 3: predict, measure the error on the ratings we know, nudge every number downhill.

```python
        predicted = global_mean + P @ Q.T                      # all 2400 at once
        error = train_mask * (ratings - predicted)             # 0 where no rating
        # Gradient of: squared error + regularisation * (size of the vectors).
        # The second part pulls every number towards 0 unless the data insists.
        P_gradient = -(error @ Q) + regularisation * P
        Q_gradient = -(error.T @ P) + regularisation * Q
        P -= learning_rate * P_gradient
        Q -= learning_rate * Q_gradient
```

`P` holds the user vectors and `Q` the film vectors. Two details carry the weight. Multiplying by `train_mask` means only known ratings produce error; the empty cells are not treated as zeros. And **regularisation** (Day 5) is not optional here. With `K = 4` the model has 400 adjustable numbers and about 800 training ratings, and some users have rated fewer than ten films. Without a penalty on large values, it fits those few ratings very closely and predicts poorly elsewhere.

## Did it work?

```text
RMSE on the held-out ratings (in stars, lower is better):
   global mean                        1.184
   item mean (popularity)             1.147
   item-based CF (cosine)             0.905
   factorisation, no regularisation   0.954
   factorisation, regularised         0.862
   (training RMSE of the two factorisations: 0.43 without regularisation, 0.52 with)
```

The baselines have an error of about 1.15 stars. Collaborative filtering cuts that to about 0.9, and the regularised factorisation to 0.86. The unregularised factorisation fits its training ratings best (0.43) and predicts new ones worse than plain collaborative filtering: overfitting, exactly as on Day 5. The example's left-hand plot shows its test error falling and then climbing again as training continues.

Do not expect the error to reach zero. The ratings contain noise that no model can predict, and here we know that for certain, because we added it.

## From predictions to recommendations

A recommender does not show predicted ratings. It shows a short list. Score every film for a user, remove what they have already rated, sort, and keep the top few:

```python
scores = global_mean + P @ Q.T
scores[train_mask] = -np.inf                     # never recommend what they already rated
top5 = np.argsort(-scores, axis=1)[:, :5]
```

```text
User 1 (hidden favourite genre: comedy). Recommended:
   4.2 stars  Karaoke Disaster [comedy]
   4.1 stars  Two Weddings Late [comedy]
   3.9 stars  The Cat Who Sued [comedy]
   3.8 stars  Soup Tuesday [comedy]
   3.7 stars  Flatmates Forever [comedy]

Share of recommendations from the user's hidden favourite genre: factorisation 75%, popularity list 26%
```

The model was never told that genres exist. It worked out from ratings alone which films go together, which is what the right-hand plot shows: the learned vectors of films in the same genre point the same way. Because the data is synthetic, we can also count: three quarters of all recommendations come from the user's hidden favourite genre, against about a quarter for the one-size-fits-all popularity list.

## What the test score does not show

**Cold start.** A new user has no ratings, so they have no vector and no neighbours. A new film has the same problem. Collaborative methods have nothing to say about either. Real systems fall back on popularity, ask a few questions at sign-up, or use descriptions of the item itself (genre, text, price), which is called **content-based** recommendation.

**Popularity bias.** Well-known items collect more ratings, so the model knows them better and recommends them more, which collects them more ratings still. Items in the long tail of the catalogue may never be shown to anyone.

**Feedback loops and filter bubbles.** A recommender helps create its own training data: people can only rate what they were shown. A user who is shown comedies watches comedies, and the system concludes it was right. Over time the range of what each person sees can narrow. This is called a **filter bubble**. Offline accuracy cannot detect it, because the test set was shaped by the same loop.

**Implicit and explicit feedback.** Star ratings are **explicit feedback**: clear, but rare. Most real systems run on **implicit feedback**: clicks, plays, purchases, time spent. It is plentiful and ambiguous. A click is not a like. A film left playing while someone slept is not a favourite. And there is no negative signal at all: not clicking may mean dislike or may mean never noticed.

## Common mistakes, and how to know it is working

*   **Treating empty cells as zeros.** A missing rating is unknown, not a rating of 0. Fill the matrix with zeros and train on all of it, and the model learns that everyone dislikes almost everything.
*   **Optimising the wrong number.** A lower RMSE on ratings does not guarantee better top-five lists. People only see the top of the list, so measure that too: of the items recommended, how many did the user go on to like?
*   **Splitting at random when time matters.** We hid random cells. In a real product you predict future behaviour from past behaviour, so, as in Lesson 48, hold out each user's most recent ratings.
*   **Skipping the baseline.** If you cannot beat the popularity list, you have built a slower popularity list.

You know a recommender is working when it beats popularity on held-out data, when its lists differ sensibly from person to person, and, the only real proof, when people shown its suggestions in a controlled comparison choose and enjoy more than people shown the baseline.

When not to build one: with a small catalogue that people can browse, with very few interactions per user, or when a recommendation can do harm and needs a reason attached to it. Then a search box, a curated list, or simple rules will serve better.

## Where this leads

Our explorer now has a model that predicts taste, and a list of reasons to distrust its score. The final lesson gathers that habit into one routine: a single model taken from the first question all the way to release and the watch kept afterwards.

---

*"The innkeeper's art is to remember who liked what; the innkeeper's duty is to mention the path nobody has tried yet."*

**End of Lesson 49**

---
