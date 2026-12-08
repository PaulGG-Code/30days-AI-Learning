These exercises practise reading model code as linear algebra: what a similarity score is really measuring, what a stack of matrices can and cannot do, and how to search and compress with nothing more than `@` and the SVD.

## Exercise 1: Every document is "similar"

A team builds a search tool. Each help-centre article is turned into an embedding vector with 384 entries, and articles are ranked against a question by similarity. Two things go wrong. First, a colleague prints the cosine similarity between random pairs of articles, finds that almost every pair scores between 0.80 and 0.95, and concludes that the embeddings are useless because "everything is similar to everything". Second, another colleague has ranked results by the raw dot product instead of the cosine, and the same three very long articles come top for nearly every question. Explain both observations and say what you would do about each.

<details>
<summary>Show answer</summary>

**Everything scores 0.80 to 0.95.** This is what the lesson saw with the digit images, where a 3 and a 0 had a cosine of 0.624 before centring and -0.161 after. If all the vectors share a large common component (all articles are help-centre prose in the same language, so a large part of every embedding says the same thing), they all point roughly the same way, and every cosine is high. That does not make them useless. The information is in the *differences*: 0.95 against 0.80 may separate "same topic" from "unrelated" perfectly well.

What to do: judge the embeddings by ranking, not by absolute values. For a set of questions with known right answers, check whether the right article comes near the top (the retrieval metrics of Lesson 43). Never set a fixed threshold such as "above 0.7 means relevant" without looking at how scores are actually spread for this model and this data. If you want the scores themselves to spread out, subtract the mean embedding of the collection from every vector before normalising, which is the centring step from the lesson. Check on the held-out questions that this helps and does not hurt.

**The long articles always win.** The dot product is `length(u) * length(v) * cos(angle)`. It rewards a long vector whatever direction it points in. If this model produces longer vectors for some articles (here, apparently the very long ones), those articles get a head start against every question. Exercise 3 shows the same effect on images: with the raw dot product, the "nearest" training images are simply the darker ones.

What to do: divide every vector by its L2 norm once, when it is stored. For unit vectors the dot product *is* the cosine, so the search code can stay a single matrix product. Then confirm that the three articles no longer dominate. (Some embedding models already return unit vectors, in which case the two scores are identical. Print `np.linalg.norm` of a few vectors to find out, instead of assuming.)

</details>

## Exercise 2: The adapter budget

A model has a weight matrix of shape 4,096 by 4,096. Three proposals are on the table for adapting it to a new task.

(a) Add a LoRA update `B @ A` of rank 8. What are the shapes of `B` and `A`, how many numbers are trained, and what share of the original matrix is that?

(b) A colleague suggests something "more powerful": insert two extra full 4,096 by 4,096 linear layers directly after the matrix, with nothing between them. What does the lesson say about this?

(c) After the rank-8 LoRA run, someone prints the eight singular values of the trained update `B @ A`: `5.1, 3.9, 2.8, 2.2, 1.9, 1.7, 1.6, 1.5`. On a different task the values were `6.0, 2.1, 0.3, 0.1, 0.04, 0.02, 0.01, 0.01`. What does each pattern suggest, and how would you check?

<details>
<summary>Show answer</summary>

**(a)** For `B @ A` to have the shape of the original, the outer sizes must be 4,096 and 4,096 and the inner sizes must both be 8: `B` is `(4096, 8)` and `A` is `(8, 4096)`. Trained numbers: `8 * 4096 + 8 * 4096 = 65,536`. The original has `4096 * 4096 = 16,777,216`, so the update is about 0.39% of it. The price is that the update can only change the matrix along 8 directions.

**(b)** Two linear layers with nothing between them are one linear layer: `W3 @ (W2 @ (W1 @ x))` equals `(W3 @ W2 @ W1) @ x`, and the product of three 4,096 by 4,096 matrices is one 4,096 by 4,096 matrix. The proposal adds 33.5 million trainable numbers and the model can still compute only what a single matrix of the same shape could compute. If the aim is to change the matrix freely, train the matrix itself (full fine-tuning). If the aim is extra capacity, the new layers need a non-linear function between them, and then you have changed the architecture, which is a much larger decision than adding an adapter.

**(c)** The second pattern falls off a cliff after two values: the update is using about two directions and the other six are close to zero. A rank of 2 would probably do the same job; rank 8 is harmless but unnecessary. The first pattern is nearly flat and still at 1.5 by the eighth value. The update is using all eight directions about equally, and nothing suggests the ninth would have been small. That is a hint that the bottleneck is cutting off something the task wanted.

A hint is all it is. Singular values describe the update, not its usefulness: the lesson's table showed a copy with a large reconstruction error that still classified almost as well. The check is the one that always decides: train at rank 16 or 32 on the first task (and rank 2 on the second), and compare the results on held-out data. Keep the smallest rank whose held-out score is not meaningfully worse.

</details>

## Exercise 3: Nearest neighbour by cosine, with one matrix product

Open the "Run it" tab and pick `exercise_3_nearest_by_cosine.py` from the file list. It classifies each of 497 unseen digit images by finding the most similar of 1,300 training images and borrowing its label. As given, it compares images with the raw dot product and gets 76.9% right. Complete the TODOs: centre the images with the training mean, scale every row to length 1, and compute all 646,100 cosines with a single `@`. Then verify that for unit vectors the squared distance equals `2 - 2 * cosine`. You are done when the cosine version scores above 97% and the check prints `True`. Before you run it, predict what will happen to the average length of the images chosen as "nearest".

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data / 16.0                        # (1797, 64), one image per row
y = digits.target
order = np.random.default_rng(0).permutation(len(X))
train, test = order[:1300], order[1300:]
X_train, y_train = X[train], y[train]         # (1300, 64)
X_test, y_test = X[test], y[test]             # (497, 64)

# --- Placeholder from the starter: raw dot products ----------------------------------
similarity = X_test @ X_train.T               # (497, 64) @ (64, 1300) -> (497, 1300)
nearest = similarity.argmax(axis=1)
accuracy = (y_train[nearest] == y_test).mean()
print(f"raw dot product:    accuracy {accuracy:.1%}")
lengths = np.linalg.norm(X_train, axis=1)
print(f"   average length of a training image {lengths.mean():.2f},"
      f" of the images chosen as 'nearest' {lengths[nearest].mean():.2f}")

# TODO 1: centre with the TRAINING mean
mean_image = X_train.mean(axis=0)             # (64,)
C_train, C_test = X_train - mean_image, X_test - mean_image

# TODO 2: every row to length 1
U_train = C_train / np.linalg.norm(C_train, axis=1, keepdims=True)
U_test = C_test / np.linalg.norm(C_test, axis=1, keepdims=True)

# TODO 3: all cosines at once
cosines = U_test @ U_train.T                  # (497, 64) @ (64, 1300) -> (497, 1300)
nearest = cosines.argmax(axis=1)
accuracy = (y_train[nearest] == y_test).mean()
print(f"cosine similarity:  accuracy {accuracy:.1%}")
print(f"   average length of the images chosen as 'nearest' {lengths[nearest].mean():.2f}")
print(f"   cosines range from {cosines.min():.2f} to {cosines.max():.2f}")

# TODO 4: for unit vectors, squared distance = 2 - 2 * cosine
squared_distance = ((U_test[0] - U_train) ** 2).sum(axis=1)       # (1300,)
print(f"squared distance equals 2 - 2 * cosine: {np.allclose(squared_distance, 2 - 2 * cosines[0])}")
print(f"   so the highest cosine ({cosines[0].max():.3f}) is also the smallest distance"
      f" ({np.sqrt(squared_distance.min()):.3f})")
```

```text
raw dot product:    accuracy 76.9%
   average length of a training image 3.86, of the images chosen as 'nearest' 4.41
cosine similarity:  accuracy 99.0%
   average length of the images chosen as 'nearest' 3.88
   cosines range from -0.77 to 0.98
squared distance equals 2 - 2 * cosine: True
   so the highest cosine (0.929) is also the smallest distance (0.377)
```

The raw dot product chose training images that were longer than average (4.41 against 3.86): darker images with more ink score highly against everything, whatever digit they show. Dividing by the lengths removes that advantage, and the chosen images are then of ordinary length (3.88). Accuracy rises from 76.9% to 99.0% with no model and no training, only a better-defined comparison.

The last check explains why nobody has to choose between "most similar" and "closest" once vectors have length 1: squared distance is `2 - 2 * cosine`, so the largest cosine and the smallest distance always pick the same neighbour. It follows from expanding `(u - v) @ (u - v)` into `u @ u + v @ v - 2 * (u @ v)` and using `u @ u = v @ v = 1`.

Note the shape comment on the similarity line. The 64s are on the inside, so they vanish, and what is left is one row per test image and one column per training image. A vector database does this same product, at a much larger size, with approximate methods to avoid comparing against every row.

</details>

## Exercise 4: Compress, then search

Open the "Run it" tab and pick `exercise_4_compress_then_search.py` from the file list. It repeats the search of exercise 3 after squeezing every image down to `k` numbers with a matrix of shape `(k, 64)`. The compressor it starts with is weak: keep the first `k` pixels. Complete the TODOs: take the SVD of the centred training images, use the first `k` rows of `Vt` as the compressor, add its accuracy and its rebuild error to the table, check that the compressed coordinates equal `U[:, :k] * s[:k]`, and find the smallest `k` whose accuracy is within one percentage point of using all 64 numbers. You are done when the table has both compressors side by side and that smallest `k` is printed.

<details>
<summary>Show answer</summary>

```python
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data / 16.0
y = digits.target
order = np.random.default_rng(0).permutation(len(X))
train, test = order[:1300], order[1300:]
mean_image = X[train].mean(axis=0)
C_train, C_test = X[train] - mean_image, X[test] - mean_image     # centred, (1300, 64) and (497, 64)
y_train, y_test = y[train], y[test]

def search_accuracy(Z_train, Z_test):
    """Nearest neighbour by cosine (exercise 3) on whatever vectors it is given."""
    U_train = Z_train / (np.linalg.norm(Z_train, axis=1, keepdims=True) + 1e-12)
    U_test = Z_test / (np.linalg.norm(Z_test, axis=1, keepdims=True) + 1e-12)
    nearest = (U_test @ U_train.T).argmax(axis=1)
    return (y_train[nearest] == y_test).mean()

def first_pixels(k):
    """A (k, 64) matrix that keeps pixels 0..k-1 and drops the rest."""
    return np.eye(64)[:k]

# TODO 1: the k strongest directions in the TRAINING images
U, s, Vt = np.linalg.svd(C_train, full_matrices=False)    # U (1300, 64), s (64,), Vt (64, 64)

def svd_directions(k):
    return Vt[:k]                                         # (k, 64)

# TODO 2: both compressors side by side
print("numbers kept   first k pixels   top k SVD directions   rebuild error (SVD)")
svd_accuracy = {}
for k in (2, 4, 8, 16, 32, 64):
    P = first_pixels(k)
    pixels = search_accuracy(C_train @ P.T, C_test @ P.T)
    P = svd_directions(k)
    Z_train, Z_test = C_train @ P.T, C_test @ P.T         # (1300, k) and (497, k)
    svd_accuracy[k] = search_accuracy(Z_train, Z_test)
    rebuilt = Z_train @ P                                 # (1300, k) @ (k, 64) -> (1300, 64)
    error = np.linalg.norm(C_train - rebuilt) / np.linalg.norm(C_train)
    print(f"{k:>12}   {pixels:>14.1%}   {svd_accuracy[k]:>20.1%}   {error:>19.3f}")

# TODO 3: the compressed coordinates are U * s
k = 8
print(f"\nC_train @ Vt[:8].T equals U[:, :8] * s[:8]: {np.allclose(C_train @ Vt[:k].T, U[:, :k] * s[:k])}")

# TODO 4: the smallest k that is good enough
full = svd_accuracy[64]
enough = min(k for k, acc in svd_accuracy.items() if acc >= full - 0.01)
print(f"all 64 numbers: {full:.1%}.  Smallest k within one point of that: {enough}"
      f"  ({svd_accuracy[enough]:.1%} with {enough / 64:.0%} of the numbers per image)")
```

```text
numbers kept   first k pixels   top k SVD directions   rebuild error (SVD)
           2            14.1%                  40.2%                 0.845
           4            21.9%                  78.3%                 0.716
           8            35.2%                  96.2%                 0.571
          16            61.4%                  98.2%                 0.388
          32            89.7%                  99.0%                 0.182
          64            99.0%                  99.0%                 0.000

C_train @ Vt[:8].T equals U[:, :8] * s[:8]: True
all 64 numbers: 99.0%.  Smallest k within one point of that: 16  (98.2% with 25% of the numbers per image)
```

Both compressors are matrices of shape `(k, 64)`, and both produce `k` numbers per image. With 8 numbers, the first eight pixels give 35.2% and the eight strongest SVD directions give 96.2%. The first pixels are the top row of the image, which is nearly blank for every digit. Each SVD direction is a weighted mix of all 64 pixels, chosen so that the first few capture as much of the variation between images as any `k` directions can.

Sixteen numbers per image, a quarter of the original, are within a point of the full result (98.2% against 99.0%), even though the rebuilt images still have a relative error of 0.388. As in the lesson, the reconstruction error overstates the damage: much of what is thrown away is variation that does not help to tell digits apart.

Two details are worth noticing. The SVD was computed on the training images only, and the same `Vt[:k]` was then applied to the test images. Fitting the compressor on all the data would let the test set influence the preparation, the leak that earlier lessons warned about. And the `np.allclose` check shows that compressing with `Vt[:k]` gives nothing new: the coordinates are `U[:, :k] * s[:k]`, the left half of the truncated SVD. This is principal component analysis, written out by hand.

</details>
