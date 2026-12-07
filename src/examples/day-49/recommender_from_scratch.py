"""
Lesson 49 Example: A recommender system from scratch, in numpy

60 users, 40 films, ratings from 1 to 5 stars, most of them missing.
We predict the missing ratings four ways and compare them on held-out ratings:

  1. global mean                 (everyone rates everything the same)
  2. item mean                   (the popularity baseline)
  3. item-based collaborative filtering with cosine similarity
  4. matrix factorisation trained by gradient descent

THE DATA IS SYNTHETIC. The films are invented, and the ratings are generated
below from hidden "taste" numbers, so that there is a real pattern to find and
we can check afterwards whether the model found it.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Forty invented films in four genres -----------------------------------------
FILMS = {
    "space":   ["Orbit Nine", "The Last Airlock", "Moons of Brass", "Signal Decay", "Star Ferry",
                "Cold Launch", "Vacuum Road", "Ion Harvest", "Dust Colony", "The Ninth Planet Job"],
    "mystery": ["The Lantern Case", "Nine Locked Doors", "A Quiet Alibi", "The Second Key",
                "Fog on Marrow Street", "Ink and Ashes", "The Pale Witness", "The Glass Ledger",
                "Letters to No One", "The Clockmaker's Debt"],
    "comedy":  ["My Uncle the Goat", "Two Weddings Late", "Soup Tuesday", "The Wrong Trombone",
                "Flatmates Forever", "Mister Pickle", "Lost in the Car Park", "Karaoke Disaster",
                "The Cat Who Sued", "Bring Your Own Chair"],
    "nature":  ["Rivers of Ice", "The Heron Year", "Under the Canopy", "Salt Marsh", "High Pasture",
                "Night of the Moths", "The Slow Reef", "Fox at Dawn", "Stone and Lichen",
                "A Year of Tides"],
}
GENRES = list(FILMS)
titles = [title for genre in GENRES for title in FILMS[genre]]
film_genre = np.repeat(np.arange(4), 10)            # genre number of each film
N_USERS, N_FILMS = 60, len(titles)

# --- 2. Generate ratings from hidden tastes -------------------------------------------
rng = np.random.default_rng(0)
taste = rng.normal(0, 0.4, (N_USERS, 4))            # how much each user likes each genre
favourite = rng.integers(0, 4, N_USERS)             # every user has one favourite genre...
disliked = (favourite + rng.integers(1, 4, N_USERS)) % 4   # ...and one they dislike
taste[np.arange(N_USERS), favourite] += 1.3
taste[np.arange(N_USERS), disliked] -= 1.3
quality = rng.normal(0, 0.5, N_FILMS)               # some films are simply better
generosity = rng.normal(0, 0.3, N_USERS)            # some users give more stars
true_score = 3.2 + taste[:, film_genre] + quality[None, :] + generosity[:, None]
ratings = np.clip(np.round(true_score + rng.normal(0, 0.5, true_score.shape)), 1, 5)

# Nobody has seen every film. Well-known films are seen (and rated) more often.
fame = rng.uniform(0.3, 1.7, N_FILMS) * 0.4
observed = rng.random((N_USERS, N_FILMS)) < fame[None, :]
print(f"{N_USERS} users x {N_FILMS} films = {ratings.size} possible ratings, "
      f"{observed.sum()} observed ({observed.mean():.0%}). The rest are unknown.")
print("Corner of the ratings matrix (rows = users, columns = films, . = not rated):")
for user in range(5):
    print("   " + " ".join(f"{ratings[user, film]:.0f}" if observed[user, film] else "."
                           for film in range(20)))

# --- 3. Hold out 20% of the observed ratings as a test set ----------------------------
users, films = np.nonzero(observed)
order = np.random.default_rng(100).permutation(len(users))
n_test = len(users) // 5
test_users, test_films = users[order[:n_test]], films[order[:n_test]]
train_mask = np.zeros_like(observed)
train_mask[users[order[n_test:]], films[order[n_test:]]] = True
test_ratings = ratings[test_users, test_films]

def rmse(predicted, actual):
    return float(np.sqrt(np.mean((np.clip(predicted, 1, 5) - actual) ** 2)))

# --- 4. Baselines ------------------------------------------------------------------------
global_mean = ratings[train_mask].mean()
n_ratings = train_mask.sum(axis=0)                                  # ratings per film
item_mean = (ratings * train_mask).sum(axis=0) / np.maximum(n_ratings, 1)
item_mean[n_ratings == 0] = global_mean          # a film nobody rated: fall back
results = {"global mean": rmse(np.full(n_test, global_mean), test_ratings),
           "item mean (popularity)": rmse(item_mean[test_films], test_ratings)}

# --- 5. Item-based collaborative filtering ------------------------------------------------
# "People who liked this film also liked..." Two films are similar if the same
# users rate both above (or both below) their own personal average.
user_mean = (ratings * train_mask).sum(axis=1) / np.maximum(train_mask.sum(axis=1), 1)
centred = np.where(train_mask, ratings - user_mean[:, None], 0.0)   # 0 = no information
norms = np.linalg.norm(centred, axis=0)
similarity = centred.T @ centred / (np.outer(norms, norms) + 1e-9)  # cosine, 40 x 40
np.fill_diagonal(similarity, 0)

def predict_item_cf(user, film, k=10):
    rated = np.flatnonzero(train_mask[user])     # films this user has rated
    sims = similarity[film, rated]
    best = np.argsort(-sims)[:k]                 # the k most similar of those
    best = best[sims[best] > 0]
    if len(best) == 0:
        return user_mean[user]
    # the user's average, plus a similarity-weighted average of how far above or
    # below that average they rated the similar films
    return user_mean[user] + sims[best] @ centred[user, rated[best]] / sims[best].sum()

cf_predictions = np.array([predict_item_cf(u, f) for u, f in zip(test_users, test_films)])
results["item-based CF (cosine)"] = rmse(cf_predictions, test_ratings)

# --- 6. Matrix factorisation by gradient descent -------------------------------------------
# Give every user a short vector and every film a short vector (K numbers each).
# Predicted rating = global mean + (user vector . film vector).
# Start random, then repeatedly nudge the vectors to shrink the error on the
# ratings we know: w = w - learning_rate * gradient, exactly as on Day 3.
def train_factorisation(k=4, regularisation=2.0, epochs=500, learning_rate=0.01):
    init = np.random.default_rng(0)
    P = init.normal(0, 0.1, (N_USERS, k))        # one row per user
    Q = init.normal(0, 0.1, (N_FILMS, k))        # one row per film
    history = []
    for epoch in range(epochs):
        predicted = global_mean + P @ Q.T                      # all 2400 at once
        error = train_mask * (ratings - predicted)             # 0 where no rating
        # Gradient of: squared error + regularisation * (size of the vectors).
        # The second part pulls every number towards 0 unless the data insists.
        P_gradient = -(error @ Q) + regularisation * P
        Q_gradient = -(error.T @ P) + regularisation * Q
        P -= learning_rate * P_gradient
        Q -= learning_rate * Q_gradient
        history.append((rmse(predicted[train_mask], ratings[train_mask]),
                        rmse(predicted[test_users, test_films], test_ratings)))
    return P, Q, np.array(history)

P_free, Q_free, history_free = train_factorisation(regularisation=0.0)
P, Q, history = train_factorisation(regularisation=2.0)
results["factorisation, no regularisation"] = history_free[-1, 1]
results["factorisation, regularised"] = history[-1, 1]

print("\nRMSE on the held-out ratings (in stars, lower is better):")
for name, score in results.items():
    print(f"   {name:<34} {score:.3f}")
print(f"   (training RMSE of the two factorisations: {history_free[-1, 0]:.2f} without "
      f"regularisation, {history[-1, 0]:.2f} with)")

# --- 7. Top-5 recommendations ----------------------------------------------------------------
scores = global_mean + P @ Q.T
scores[train_mask] = -np.inf                     # never recommend what they already rated
top5 = np.argsort(-scores, axis=1)[:, :5]
popular = np.argsort(-np.where(n_ratings >= 5, item_mean, 0))[:5]
print("\nMost popular films (the same list for everyone):")
print("   " + ", ".join(f"{titles[f]} [{GENRES[film_genre[f]]}]" for f in popular))
for user in [0, 1, 2]:
    print(f"\nUser {user} (hidden favourite genre: {GENRES[favourite[user]]}). Recommended:")
    for film in top5[user]:
        print(f"   {scores[user, film]:.1f} stars  {titles[film]} [{GENRES[film_genre[film]]}]")

# Because the data is synthetic we can check against the hidden truth.
hits = (film_genre[top5] == favourite[:, None]).mean()
popular_hits = (film_genre[popular][None, :] == favourite[:, None]).mean()
print(f"\nShare of recommendations from the user's hidden favourite genre: "
      f"factorisation {hits:.0%}, popularity list {popular_hits:.0%}")

# --- Figure -----------------------------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(history_free[:, 0], color="tab:red", linestyle=":", label="train, no regularisation")
left.plot(history_free[:, 1], color="tab:red", label="test, no regularisation")
left.plot(history[:, 0], color="tab:blue", linestyle=":", label="train, regularised")
left.plot(history[:, 1], color="tab:blue", label="test, regularised")
left.set_xlabel("epoch")
left.set_ylabel("RMSE (stars)")
left.set_title("Learning curves")
left.legend()
unit = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
image = right.imshow(unit @ unit.T, cmap="coolwarm", vmin=-1, vmax=1)
right.set_xticks([5, 15, 25, 35])
right.set_xticklabels(GENRES)
right.set_yticks([5, 15, 25, 35])
right.set_yticklabels(GENRES)
right.set_title("Similarity of the learned film vectors")
fig.colorbar(image, ax=right)
plt.tight_layout()
plt.show()
