These exercises practise thinking like a recommender's builder: what to do when there is no data yet, how a system can fool its own test score, and how to build and tune the two classic methods yourself.

## Exercise 1: Opening day at the bookshop

A second-hand bookshop launches an app with 5,000 books and, on day one, no ratings at all. The owner has read about matrix factorisation and wants it live for the launch. Explain why that cannot work yet, what the app should show a brand-new visitor instead, and what has to be true before collaborative filtering is worth switching on.

<details>
<summary>Show answer</summary>

Matrix factorisation learns a vector for each user and each book from ratings. With no ratings there is nothing to learn from: every vector stays at its random starting value and every prediction is noise. This is the cold-start problem in its purest form, for all users and all items at once.

What to show instead, using only what exists on day one:

*   **Content-based suggestions.** The shop knows each book's genre, author and description. "More by this author" and "more in this genre" need no ratings.
*   **Curated and popular lists.** Staff picks at first, then the most borrowed or bought once there are a few weeks of sales.
*   **A short question at sign-up** ("pick three genres you like") gives a new user a starting profile.

Meanwhile, record every interaction. Collaborative filtering becomes worth trying when a typical active user has interacted with several books and a typical book has several interactions, and it has earned its place only when, on held-out data, it beats the popularity list. Even then, new books and new users will keep arriving with no history, so the day-one fallbacks stay in the system for good.

</details>

## Exercise 2: The video app that got "more accurate"

A video app trains its recommender on implicit feedback: a video counts as "liked" if the user watched more than 30 seconds of it. The app also autoplays the next recommended video. Three months after launch, the team reports its best offline score ever at predicting which videos users will watch. At the same time, most home pages are dominated by the same few channels, and users say the app feels repetitive. How can both be true? Suggest two changes.

<details>
<summary>Show answer</summary>

The system is grading its own homework. Three things combine:

*   **The signal is weak.** Thirty seconds of an autoplayed video is not a like. Many of those "likes" are people who had not yet reached for the skip button, or had walked away.
*   **The feedback loop.** What is recommended gets autoplayed, what is autoplayed gets counted as liked, and what is liked gets recommended more. The model's predictions cause the data that confirms them.
*   **Popularity bias.** Channels that got an early lead collect the most "likes", so they are recommended to everyone, and channels nobody was shown can never collect evidence.

The offline score rises because the test data comes from the same loop: predicting "will watch" is easy when the system itself decides what gets watched. The score measures how well the model predicts its own influence, not whether people are pleased.

Changes (any two): use a stronger signal, such as finishing the video, an explicit like, or returning to the channel by choice, and do not count autoplayed views; reserve a small share of slots for items outside the model's top choices, so that new and niche videos can gather evidence; evaluate with a controlled comparison between groups of users on a measure of satisfaction (do they come back next week?) instead of an offline score alone; track how varied each user's recommendations are, and treat a steady narrowing as a fault.

</details>

## Exercise 3: User-based collaborative filtering

Open the "Run it" tab and pick `exercise_3_user_based_cf.py` from the file list. It rebuilds the lesson's synthetic ratings and prints the popularity baseline (RMSE 1.147) next to a placeholder predictor that scores 1.184. Complete the TODOs: build the 60 by 60 cosine similarity matrix between users, then predict a rating from the ten most similar users who rated that film. You are done when user-based CF scores below 1.0, and when user 0's three nearest neighbours are printed with their favourite genres. Before you run it, guess what those genres will be.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's synthetic ratings, in compact form ---------------------------------
N_USERS, N_FILMS = 60, 40
film_genre = np.repeat(np.arange(4), 10)
rng = np.random.default_rng(0)
taste = rng.normal(0, 0.4, (N_USERS, 4))
favourite = rng.integers(0, 4, N_USERS)
disliked = (favourite + rng.integers(1, 4, N_USERS)) % 4
taste[np.arange(N_USERS), favourite] += 1.3
taste[np.arange(N_USERS), disliked] -= 1.3
quality = rng.normal(0, 0.5, N_FILMS)
generosity = rng.normal(0, 0.3, N_USERS)
true_score = 3.2 + taste[:, film_genre] + quality[None, :] + generosity[:, None]
ratings = np.clip(np.round(true_score + rng.normal(0, 0.5, true_score.shape)), 1, 5)
fame = rng.uniform(0.3, 1.7, N_FILMS) * 0.4
observed = rng.random((N_USERS, N_FILMS)) < fame[None, :]

# --- The same 80/20 split of the observed ratings ---------------------------------------
users, films = np.nonzero(observed)
order = np.random.default_rng(100).permutation(len(users))
n_test = len(users) // 5
test_users, test_films = users[order[:n_test]], films[order[:n_test]]
train_mask = np.zeros_like(observed)
train_mask[users[order[n_test:]], films[order[n_test:]]] = True
test_ratings = ratings[test_users, test_films]

def rmse(predicted, actual):
    return float(np.sqrt(np.mean((np.clip(predicted, 1, 5) - actual) ** 2)))

# --- Baseline ------------------------------------------------------------------------------
n_ratings = train_mask.sum(axis=0)
item_mean = (ratings * train_mask).sum(axis=0) / np.maximum(n_ratings, 1)
print(f"item mean (popularity) baseline:  RMSE {rmse(item_mean[test_films], test_ratings):.3f}")

# --- User-based collaborative filtering -----------------------------------------------------
# Each user's ratings, measured from their own average. 0 means "no information".
user_mean = (ratings * train_mask).sum(axis=1) / np.maximum(train_mask.sum(axis=1), 1)
centred = np.where(train_mask, ratings - user_mean[:, None], 0.0)    # 60 rows x 40 columns

lengths = np.linalg.norm(centred, axis=1)
similarity = centred @ centred.T / (np.outer(lengths, lengths) + 1e-9)
np.fill_diagonal(similarity, 0)

def predict_user_cf(user, film, k=10):
    raters = np.flatnonzero(train_mask[:, film])   # users who rated this film
    sims = similarity[user, raters]
    best = np.argsort(-sims)[:k]                   # the k most similar raters
    best = best[sims[best] > 0]
    if len(best) == 0:
        return user_mean[user]
    return user_mean[user] + sims[best] @ centred[raters[best], film] / sims[best].sum()

predictions = np.array([predict_user_cf(u, f) for u, f in zip(test_users, test_films)])
print(f"user-based CF:                    RMSE {rmse(predictions, test_ratings):.3f}")

GENRES = ["space", "mystery", "comedy", "nature"]
print(f"\nUser 0's favourite genre: {GENRES[favourite[0]]}. Most similar users:")
for neighbour in np.argsort(-similarity[0])[:3]:
    print(f"   user {neighbour:>2}  similarity {similarity[0, neighbour]:.2f}  "
          f"favourite genre: {GENRES[favourite[neighbour]]}")
```

Output:

```text
item mean (popularity) baseline:  RMSE 1.147
user-based CF:                    RMSE 0.900

User 0's favourite genre: mystery. Most similar users:
   user 50  similarity 0.43  favourite genre: mystery
   user 13  similarity 0.40  favourite genre: mystery
   user 33  similarity 0.35  favourite genre: mystery
```

User-based CF reaches 0.900, about the same as the lesson's item-based version (0.905) and far better than the baseline. The neighbours explain why it works: the three users most similar to user 0 all share user 0's hidden favourite genre, although the code never looks at `favourite` until the final print. Similar ratings reveal similar taste.

In practice the choice between the two versions is often about numbers. A service usually has far more users than items, and an item's ratings change slowly, so a table of item-to-item similarities is smaller and can be recomputed less often.

</details>

## Exercise 4: Tune the factorisation honestly

Open the "Run it" tab and pick `exercise_4_tune_factorisation.py`. This extends the lesson's example. The observed ratings are now split three ways (train, validation, test), and the script tries a single poor setting: `K=8` with no regularisation. Try all twelve combinations of `K` in 2, 4, 8 and regularisation in 0.0, 0.5, 2.0, 5.0, choose the one with the lowest validation RMSE, and only then compute its test RMSE. You are done when twelve validation scores are printed and the chosen setting's test RMSE is below 1.0.

<details>
<summary>Show answer</summary>

```python
import numpy as np

# --- The lesson's synthetic ratings, in compact form ---------------------------------
N_USERS, N_FILMS = 60, 40
film_genre = np.repeat(np.arange(4), 10)
rng = np.random.default_rng(0)
taste = rng.normal(0, 0.4, (N_USERS, 4))
favourite = rng.integers(0, 4, N_USERS)
disliked = (favourite + rng.integers(1, 4, N_USERS)) % 4
taste[np.arange(N_USERS), favourite] += 1.3
taste[np.arange(N_USERS), disliked] -= 1.3
quality = rng.normal(0, 0.5, N_FILMS)
generosity = rng.normal(0, 0.3, N_USERS)
true_score = 3.2 + taste[:, film_genre] + quality[None, :] + generosity[:, None]
ratings = np.clip(np.round(true_score + rng.normal(0, 0.5, true_score.shape)), 1, 5)
fame = rng.uniform(0.3, 1.7, N_FILMS) * 0.4
observed = rng.random((N_USERS, N_FILMS)) < fame[None, :]

# --- Three-way split of the observed ratings: 60% / 20% / 20% ------------------------------
users, films = np.nonzero(observed)
order = np.random.default_rng(100).permutation(len(users))
n_part = len(users) // 5
test = (users[order[:n_part]], films[order[:n_part]])
validation = (users[order[n_part:2 * n_part]], films[order[n_part:2 * n_part]])
train_mask = np.zeros_like(observed)
train_mask[users[order[2 * n_part:]], films[order[2 * n_part:]]] = True
global_mean = ratings[train_mask].mean()
print(f"{train_mask.sum()} training ratings, {n_part} validation, {n_part} test")

def rmse(predicted, actual):
    return float(np.sqrt(np.mean((np.clip(predicted, 1, 5) - actual) ** 2)))

def train_factorisation(k, regularisation, epochs=500, learning_rate=0.01):
    """The lesson's training loop. Returns the full 60 x 40 table of predictions."""
    init = np.random.default_rng(0)
    P = init.normal(0, 0.1, (N_USERS, k))
    Q = init.normal(0, 0.1, (N_FILMS, k))
    for epoch in range(epochs):
        error = train_mask * (ratings - (global_mean + P @ Q.T))
        P_gradient = -(error @ Q) + regularisation * P
        Q_gradient = -(error.T @ P) + regularisation * Q
        P -= learning_rate * P_gradient
        Q -= learning_rate * Q_gradient
    return global_mean + P @ Q.T

def score(predictions, part):
    """RMSE of a prediction table on one part of the data (validation or test)."""
    return rmse(predictions[part], ratings[part])

# --- One setting, to show the pieces working -------------------------------------------------
predictions = train_factorisation(k=8, regularisation=0.0)
print(f"K=8, regularisation=0.0:  train RMSE {rmse(predictions[train_mask], ratings[train_mask]):.3f}, "
      f"validation RMSE {score(predictions, validation):.3f}")

print("\nValidation RMSE for each setting:")
best_k, best_regularisation, best_score = None, None, np.inf
for k in [2, 4, 8]:
    for regularisation in [0.0, 0.5, 2.0, 5.0]:
        validation_score = score(train_factorisation(k, regularisation), validation)
        print(f"   K={k}  regularisation={regularisation:<4}  {validation_score:.3f}")
        if validation_score < best_score:
            best_k, best_regularisation, best_score = k, regularisation, validation_score

final = train_factorisation(best_k, best_regularisation)
print(f"\nChosen setting: K={best_k}, regularisation={best_regularisation}")
print(f"Test RMSE of the chosen setting: {score(final, test):.3f}")
print(f"Test RMSE of always predicting the global mean: "
      f"{rmse(np.full(n_part, global_mean), ratings[test]):.3f}")
```

Output:

```text
613 training ratings, 203 validation, 203 test
K=8, regularisation=0.0:  train RMSE 0.070, validation RMSE 1.344

Validation RMSE for each setting:
   K=2  regularisation=0.0   1.349
   K=2  regularisation=0.5   1.266
   K=2  regularisation=2.0   1.101
   K=2  regularisation=5.0   1.102
   K=4  regularisation=0.0   1.136
   K=4  regularisation=0.5   0.971
   K=4  regularisation=2.0   0.959
   K=4  regularisation=5.0   1.085
   K=8  regularisation=0.0   1.344
   K=8  regularisation=0.5   1.185
   K=8  regularisation=2.0   1.048
   K=8  regularisation=5.0   1.085

Chosen setting: K=4, regularisation=2.0
Test RMSE of the chosen setting: 0.945
Test RMSE of always predicting the global mean: 1.190
```

Read the first line of output again: with `K=8` and no regularisation the model fits its training ratings almost perfectly (0.070) and predicts unseen ones worse than the global mean would (1.344 against roughly 1.19). That is what overfitting looks like in a recommender.

The table shows both ways to go wrong. Too little regularisation, and the vectors memorise. Too much (5.0), and they are squeezed towards zero until every prediction is close to the global mean. `K=2` is too small to hold four genres; `K=8` has more freedom than 613 ratings can pin down. The best setting, `K=4` with regularisation 2.0, happens to be the one the lesson used, and its test RMSE of 0.945 is a little worse than the lesson's 0.862 because this model trained on fewer ratings: a fifth of them was set aside for validation. Having chosen the settings, you would normally retrain on train and validation together.

</details>
