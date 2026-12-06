"""
Day 4, Exercise 3: Cluster flowers without looking at their names

The iris dataset has 150 flowers, each described by 4 measurements.
It also records the species of each flower, but K-Means must NOT see that.
We only use the species at the very end, to check what K-Means found.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data                                 # 150 rows, 4 measurements
species = iris.target_names[iris.target]      # the hidden "answer", not used for clustering

# Scale the features so that each measurement counts equally
X_scaled = StandardScaler().fit_transform(X)
print(f"Data shape: {X_scaled.shape}")

# TODO 1 (elbow method): for k = 1, 2, 3, 4, 5, 6 fit
#         KMeans(n_clusters=k, random_state=42, n_init=10) on X_scaled
#         and print k together with model.inertia_ (one line per k).

# TODO 2: fit K-Means with k = 3 and store the cluster of each flower
#         in a variable called labels (model.labels_ or fit_predict).

# TODO 3: compare the clusters with the real species using
#         print(pd.crosstab(species, labels, rownames=["species"], colnames=["cluster"]))

print("No clusters yet. Follow the TODO comments.")
