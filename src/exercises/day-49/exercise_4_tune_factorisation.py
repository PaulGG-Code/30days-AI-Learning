"""
Lesson 49, Exercise 4: Tune the factorisation without touching the test set

This extends the lesson's example. Matrix factorisation has two settings you
must choose: K, the length of each vector, and the regularisation strength.
The lesson used K=4 and 2.0. Were those good choices? Find out properly:

  - split the observed ratings three ways: train / validation / test
  - try a grid of settings, scoring each on the VALIDATION ratings
  - pick the best, then open the test set exactly once (Day 5, Day 25)

The script runs as it is, but it only tries one (poor) setting.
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

# TODO 1: loop over K in [2, 4, 8] and regularisation in [0.0, 0.5, 2.0, 5.0].
#         Train each of the 12 combinations and print its validation RMSE.
# TODO 2: remember the combination with the LOWEST validation RMSE.
best_k, best_regularisation = 8, 0.0             # placeholder: not chosen yet

# TODO 3: train once more with the best setting and print its TEST RMSE.
#         This is the only time the test ratings are used.
print(f"\nChosen setting: K={best_k}, regularisation={best_regularisation}")
print("Test RMSE of the chosen setting: (not computed yet)")
