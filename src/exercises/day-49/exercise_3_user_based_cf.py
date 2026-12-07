"""
Lesson 49, Exercise 3: User-based collaborative filtering

The lesson's example compared FILMS ("people who liked this also liked...").
Here you compare USERS instead: to guess how Ana will rate a film, find the
users whose taste is most like hers and see how they rated it.

Same synthetic data as the lesson (60 users, 40 invented films, ratings 1-5
generated from hidden tastes). The script runs as it is, but the user-based
predictor is a placeholder that returns the user's own average rating.
"""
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

# TODO 1: build the 60 x 60 matrix of cosine similarities between USERS.
#         Cosine similarity of rows a and b = (a . b) / (length of a * length of b).
#         Hint: centred @ centred.T gives every dot product at once, and
#         np.linalg.norm(centred, axis=1) gives every row's length.
#         Then set the diagonal to 0, so that nobody is their own neighbour.
similarity = np.zeros((N_USERS, N_USERS))        # placeholder

def predict_user_cf(user, film, k=10):
    raters = np.flatnonzero(train_mask[:, film])   # users who rated this film
    # TODO 2: look up this user's similarity to each rater. Keep the k most
    #         similar raters whose similarity is above 0. If there are none,
    #         return user_mean[user].
    # TODO 3: return user_mean[user] plus the similarity-weighted average of
    #         those neighbours' centred ratings of this film:
    #         sum(similarity * centred rating) / sum(similarity)
    return user_mean[user]                         # placeholder

predictions = np.array([predict_user_cf(u, f) for u, f in zip(test_users, test_films)])
print(f"user-based CF:                    RMSE {rmse(predictions, test_ratings):.3f}")

# TODO 4: print user 0's three most similar users with their favourite genres
#         (favourite[u] is a number from 0 to 3), next to user 0's own.
