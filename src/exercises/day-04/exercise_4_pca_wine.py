"""
Day 4, Exercise 4: Squeeze 13 features into 2 with PCA

The wine dataset describes 178 wines with 13 chemical measurements each.
Thirteen dimensions cannot be drawn on a page. Use PCA to reduce them to
two, and see how much of the information survives.
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

wine = load_wine()
X = wine.data
print(f"Original shape: {X.shape}")

# The features are on very different scales. Look at two of them:
print(f"Average 'hue':     {X[:, 10].mean():8.2f}")
print(f"Average 'proline': {X[:, 12].mean():8.2f}")

# TODO 1: run PCA(n_components=2) directly on X (no scaling).
#         Print pca.explained_variance_ratio_ rounded to 3 decimals.
#         This is the share of the total variance each component keeps.

# TODO 2: scale X with StandardScaler().fit_transform(X), then run
#         PCA(n_components=2) on the scaled data. Print the reduced shape,
#         the explained variance ratio of each component (3 decimals),
#         and their total.

print("PCA not run yet. Follow the TODO comments.")
