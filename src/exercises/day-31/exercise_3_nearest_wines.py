"""
Lesson 31, Exercise 3: The most similar wines, without a loop

Which wines are chemically closest to wine number 152? "Close" means a small
distance: subtract the two wines' measurements, square the differences, add
them up and take the square root.

The script runs as it is, but it uses placeholders, so the "nearest" wines it
prints are just wines 1 to 5 (all of the wrong variety). Fill in the three TODOs. No for loops allowed:
every step is one line of numpy.
"""
import numpy as np
from sklearn.datasets import load_wine

wine = load_wine()
X = wine.data                         # shape (178, 13)
y = wine.target                       # variety of each wine: 0, 1 or 2
QUERY = 152                           # the wine we want neighbours for
print("X shape:", X.shape, f"  wine {QUERY} is variety", y[QUERY])


def nearest_wines(features, query, how_many=5):
    """Return the row numbers of the wines closest to wine `query` (not counting itself)."""
    # TODO 2: compute the distance from the query wine to EVERY wine in one go.
    #   - features - features[query] broadcasts (178, 13) - (13,)
    #   - square it, sum along axis=1, then np.sqrt
    #   The result must have shape (178,).
    distances = np.arange(len(features), dtype=float)    # placeholder: not real distances

    # TODO 3: np.argsort(distances) gives the row numbers from nearest to farthest.
    #   Position 0 is the query wine itself (distance 0), so return positions 1 to how_many.
    order = np.arange(len(features))                     # placeholder: no sorting yet
    return order[1:how_many + 1]


# TODO 1: standardise the columns: subtract each column's mean and divide by
#         its standard deviation (use axis=0). The lesson's section 4 shows how.
X_std = X.copy()                      # placeholder: not standardised yet

for label, features in [("raw features", X), ("standardised features", X_std)]:
    neighbours = nearest_wines(features, QUERY)
    same = int((y[neighbours] == y[QUERY]).sum())
    print(f"\nUsing {label}:")
    print("  five nearest wines:", neighbours)
    print("  their varieties:   ", y[neighbours])
    print(f"  {same} of 5 are the same variety as wine {QUERY}")
