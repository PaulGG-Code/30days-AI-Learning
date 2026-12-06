These exercises practise recognising unsupervised problems, running K-Means by hand and in code, and using PCA to shrink a dataset.

## Exercise 1: Which kind of learning?

For each task, say whether it is supervised or unsupervised. If it is unsupervised, say whether it is clustering or dimensionality reduction.

1. A music service has listening histories for a million users and wants to discover what types of listener exist.
2. A hospital has 20,000 X-rays, each marked by a doctor as "fracture" or "no fracture", and wants a model that marks new ones.
3. A survey has 200 questions per person. A researcher wants to draw every respondent as a dot on a single flat chart.
4. A bank has 500 past loans, each recorded as repaid or not repaid, and wants to predict the outcome of new applications.
5. A news site wants to group today's 3,000 articles so that articles about the same event sit together. Nobody has listed the events in advance.

<details>
<summary>Show answer</summary>

1. **Unsupervised, clustering.** There are no labels saying what type each listener is; the groups have to be discovered.
2. **Supervised** (classification). Every example has a label supplied by a doctor.
3. **Unsupervised, dimensionality reduction.** 200 numbers per person have to be reduced to 2 so that they can be plotted.
4. **Supervised** (classification). The outcome of each past loan is the label.
5. **Unsupervised, clustering.** The groups are not known beforehand.

The question to ask each time is: does the data come with the answer we want the model to produce? If yes, it is supervised.

</details>

## Exercise 2: K-Means by hand

Six shops are spread along one street, at positions 1, 2, 3, 10, 11 and 12 (in hundreds of metres). Run K-Means with `k = 2` on paper, starting with the centroids at positions **2** and **3**. For each round, write down which points belong to which centroid and where the centroids move to. Stop when the assignments no longer change. How many rounds did it take, and what are the final clusters and centroids?

<details>
<summary>Show answer</summary>

**Round 1.** Assign each point to the nearer centroid (2 or 3):
- Points 1 and 2 are nearer to 2.
- Points 3, 10, 11 and 12 are nearer to 3.

Update: the first centroid moves to the mean of 1 and 2, which is **1.5**. The second moves to the mean of 3, 10, 11 and 12, which is 36 / 4 = **9**.

**Round 2.** Assign to the nearer of 1.5 and 9:
- Points 1, 2 and 3 are nearer to 1.5 (point 3 is 1.5 away from the first centroid and 6 away from the second, so it changes cluster).
- Points 10, 11 and 12 are nearer to 9.

Update: the centroids move to the means, **2** and **11**.

**Round 3.** Assign to the nearer of 2 and 11: nothing changes, so the algorithm stops.

Final clusters: {1, 2, 3} with centroid 2, and {10, 11, 12} with centroid 11. The starting centroids were poor, both sitting inside the left-hand group, and the algorithm still found the two obvious groups in three rounds. Note that the final centroid 11 is one of the data points, but the intermediate centroids 1.5 and 9 were not: a centroid is an average, not a member of the data.

</details>

## Exercise 3: Cluster flowers without their names

Open the "Run it" tab and pick `exercise_3_kmeans_iris.py` from the file list. It loads the iris dataset (150 flowers, 4 measurements each) and scales it. Follow the `# TODO` comments to:

1. print the inertia of K-Means for `k` from 1 to 6 (the elbow method),
2. cluster the flowers with `k = 3`,
3. print a table comparing the clusters with the real species.

You are done when you can answer: where is the elbow, and which species did K-Means separate well and which did it mix up?

<details>
<summary>Show answer</summary>

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
species = iris.target_names[iris.target]

X_scaled = StandardScaler().fit_transform(X)
print(f"Data shape: {X_scaled.shape}")

# 1. Elbow method: how does inertia fall as k grows?
print("\n k   inertia")
for k in range(1, 7):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    print(f"{k:2d}   {model.inertia_:7.1f}")

# 2. Cluster with k = 3
model = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)

# 3. Only now do we look at the species, to see what the clusters mean
print()
print(pd.crosstab(species, labels, rownames=["species"], colnames=["cluster"]))
```

Expected output:

```
Data shape: (150, 4)

 k   inertia
 1     600.0
 2     222.4
 3     139.8
 4     114.1
 5      90.9
 6      81.5

cluster      0   1   2
species
setosa       0  50   0
versicolor  39   0  11
virginica   14   0  36
```

Inertia falls sharply from `k = 1` to `k = 2`, noticeably from 2 to 3, and only gently after that. The bend is at 2 or 3: this is a real example of the elbow not being perfectly sharp.

The table explains why. One cluster contains all 50 setosa flowers and nothing else, so setosa is clearly different from the rest. Versicolor and virginica overlap: 11 versicolor and 14 virginica flowers ended up in the "wrong" cluster. K-Means was never told that three species exist. Purely from the measurements, the data looks like one very distinct group plus one larger group that can be split in two less cleanly. The cluster numbers 0, 1 and 2 have no meaning of their own; they are just names for the groups.

</details>

## Exercise 4: Squeeze 13 features into 2 with PCA

Open the "Run it" tab and pick `exercise_4_pca_wine.py`. The wine dataset has 178 wines with 13 chemical measurements each. Follow the `# TODO` comments to:

1. run PCA with 2 components on the raw data and print the explained variance ratio,
2. scale the data with `StandardScaler`, run PCA with 2 components again, and print the reduced shape, the explained variance ratio and the total.

You are done when you can explain why the first result looks better than the second but is not.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

wine = load_wine()
X = wine.data
print(f"Original shape: {X.shape}")

print(f"Average 'hue':     {X[:, 10].mean():8.2f}")
print(f"Average 'proline': {X[:, 12].mean():8.2f}")

# 1. PCA without scaling
pca_raw = PCA(n_components=2)
pca_raw.fit_transform(X)
print("\nWithout scaling:")
print("  Explained variance ratio:", np.round(pca_raw.explained_variance_ratio_, 3))

# 2. PCA after scaling
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_scaled)
print("\nWith scaling:")
print(f"  Reduced shape: {X_reduced.shape}")
print("  Explained variance ratio:", np.round(pca.explained_variance_ratio_, 3))
print(f"  Total kept by 2 components: {pca.explained_variance_ratio_.sum():.1%}")
```

Expected output:

```
Original shape: (178, 13)
Average 'hue':         0.96
Average 'proline':   746.89

Without scaling:
  Explained variance ratio: [0.998 0.002]

With scaling:
  Reduced shape: (178, 2)
  Explained variance ratio: [0.362 0.192]
  Total kept by 2 components: 55.4%
```

Without scaling, the first component appears to keep 99.8% of the variance. That looks like a triumph, but it is an artefact. The feature "proline" has values in the hundreds while "hue" is around 1, so nearly all of the raw variance belongs to proline, and the first component is little more than the proline column. The other twelve measurements have been ignored.

After scaling, every feature counts equally. Two components now keep 55.4% of the variance: the 13 columns have been reduced to 2 while keeping over half of the information, which is enough for a useful 2D picture. The lower number is the honest one. This is the same reason the lesson scales features before K-Means.

</details>
