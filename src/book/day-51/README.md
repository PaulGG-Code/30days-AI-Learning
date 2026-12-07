
# Lesson 51: Linear algebra for machine learning: vectors, matrices and what they do

## The language the maps are drawn in

Our explorer has built a neural network, an autograd engine, a transformer and a small GPT. Looking back over that code, one symbol appears on almost every line that matters: `@`. A layer is `X @ W`. Attention is a query matrix times a key matrix. LoRA is `B @ A`. The explorer has been speaking a language fluently without ever studying its grammar.

The next four lessons are that grammar: linear algebra, calculus, probability and information theory. Everything about how a large language model is built rests on them, and the later lessons will lean on them without stopping to explain. We will not prove anything. Every idea is a few lines of numpy that you can run and check.

This lesson is **linear algebra**: the mathematics of lists of numbers and of the tables that transform them. One example runs all the way through: scikit-learn's 8 by 8 images of handwritten digits, the dataset Lesson 35 trained on. The example file is `linear_algebra_for_ml.py`.

## Vectors: points, directions and one number for similarity

A **vector** is an ordered list of numbers. A digit image has 64 pixel values, so it is a vector with 64 **dimensions** (entries). There are two ways to picture a vector, and both are useful. It is a **point**: one location in a space with 64 axes. It is also a **direction**: an arrow from the origin (the all-zeros point) to that location, with a length.

The **length** of a vector, also called its **norm**, is the square root of the sum of its squared entries: Pythagoras in 64 dimensions. In numpy it is `np.linalg.norm(v)`.

The **dot product** of two vectors of the same size multiplies them entry by entry and adds up the results: `u @ v` is `sum(u[i] * v[i])`. It is one number, and it is large when the two vectors have large entries in the same places. The dot product also has a geometric meaning: it equals `length(u) * length(v) * cos(angle between them)`. Divide out the two lengths and what remains is the **cosine similarity**, which depends only on direction: 1 for the same direction, 0 for perpendicular (unrelated), -1 for opposite.

```python
def cosine(u, v):
    """Dot product divided by both lengths: 1 = same direction, 0 = unrelated, -1 = opposite."""
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
```

Take two different handwritten 3s and one 0:

```text
   length of the first 3:      3.396   (square root of the sum of squares)
   dot product, 3 with 3:      11.410      3 with 0: 7.344
   cosine,      3 with 3:      0.880       3 with 0: 0.624
   after subtracting the mean image:  3 with 3: 0.572   3 with 0: -0.161
   400 images, all pairs:  same digit 0.495   different digits -0.049
```

The two 3s are more alike than the 3 and the 0, but 0.624 is a high score for two different digits. The reason is that pixel values are never negative, so every image points into the same corner of the space. Subtracting the average image from each one (**centring**) removes what all images share. After that, the 3 and the 0 score below zero, and over 400 images the averages are 0.495 for pairs of the same digit and about zero for different digits.

This is exactly the comparison that Day 11's word embeddings and Lesson 43's retrieval rely on: turn each thing into a vector, and let the cosine say how alike two things are. The centring effect is real there too. If all your embeddings share a large common component, all cosines look high, and only the differences between them carry information.

## A matrix is a machine that moves vectors

A **matrix** is a rectangular table of numbers with a **shape**, written rows by columns. You can treat it as data (our 1,797 images stacked as a 1797 by 64 table). The more important reading is that a matrix is a **transformation**: a machine that takes a vector in and gives a vector out. A matrix of shape `(m, n)` takes vectors with `n` entries and returns vectors with `m` entries.

Two dimensions are enough to see it, and small enough to check by hand:

```python
rotate = np.array([[0.0, -1.0],
                   [1.0,  0.0]])                  # quarter turn anticlockwise
stretch = np.array([[2.0, 0.0],
                    [0.0, 0.5]])                  # double x, halve y
v = np.array([1.0, 1.0])
```

```text
   v = [1. 1.]   rotate @ v = [-1.  1.]   stretch @ v = [2.  0.5]
   rotate then stretch: [-2.   0.5]   as ONE matrix (stretch @ rotate) @ v: [-2.   0.5]
   stretch then rotate: [-0.5  2. ]   order matters: A @ B is not B @ A
```

Matrix transformations can rotate, stretch, squash, reflect and project, and any combination of those. They are called **linear** because they keep straight lines straight and leave the origin where it is. That restriction is what makes them cheap to compute and easy to reason about. It is also why a network needs something else between its matrices, as we are about to see.

## A matrix as a layer

How is the output computed? **Each entry of `W @ x` is the dot product of one row of `W` with `x`.** A matrix times a vector is a stack of similarity measurements, one per row.

That gives a classifier with no training loop at all. Make each row of `W` a template: the average centred image of one digit. Then `W @ x` holds ten scores, one for how well `x` matches each template.

```python
W = np.stack([Xc[train][y[train] == k].mean(axis=0) for k in range(10)])   # (10, 64)
b = -0.5 * (W ** 2).sum(axis=1)                   # (10,) stops a template winning just by being large
x = Xc[test[0]]
scores = W @ x + b                                # (10, 64) @ (64,) -> (10,)
```

```text
   W (10, 64) @ x (64,) -> scores (10,)
   scores = [-2.251 -1.105 -1.266 -1.873 -1.165  1.427 -1.584  0.126 -0.398 -1.937]
   score 4 by hand, W[4] @ x + b[4] = -1.165: each output is one dot product with one row
   largest score: digit 5   true digit: 5
```

`W @ x + b` is precisely the **linear layer** of Lesson 35 (`b` is the **bias**, one number added to each score). The only difference is where the numbers in `W` came from: there, gradient descent found them; here, we averaged. A trained layer is the same object. Each row is a pattern the layer has learned to look for, and each output says how strongly the input matches it.

## Multiplying matrices: composition, and why shapes must match

Applying one matrix and then another is itself a matrix transformation, and the matrix that does both in one step is the **matrix product**. If `A` is applied first and `B` second, the combined matrix is `B @ A` (read right to left, like nested function calls). We saw it above: `(stretch @ rotate) @ v` gave the same answer as rotating and then stretching.

The shape rule follows from the meaning. `A` of shape `(16, 64)` turns 64 numbers into 16. `B` of shape `(10, 16)` expects 16 numbers. So `B @ A` works, and has shape `(10, 64)`: the inner sizes must be equal, and the outer sizes are what is left.

```text
   B (10, 16) @ A (16, 64) -> (10, 64)   (inner sizes 16 and 16 meet and vanish)
   B @ (A @ x) equals (B @ A) @ x: True
   A @ B fails, 64 does not meet 10:
     matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 10 is different from 64)
```

Learn to read that error from its last bracket: the sizes that should have met were 10 and 64. Entry `[i, j]` of a product is the dot product of row `i` of the left matrix with column `j` of the right, which is why those two lengths must agree.

Two consequences matter for neural networks. First, order matters: `stretch @ rotate` and `rotate @ stretch` are different matrices. Second, look again at `B @ (A @ x) == (B @ A) @ x`. Two linear layers in a row do nothing that one layer could not do. However many matrices you stack, the result collapses into a single matrix. This is the reason every network puts a non-linear function such as ReLU between its layers.

## Transpose, and a whole batch at once

The **transpose** of a matrix, `W.T`, swaps rows and columns: entry `[i, j]` moves to `[j, i]`, and shape `(10, 64)` becomes `(64, 10)`. It has one rule worth memorising: the transpose of a product reverses the order, `(B @ A).T == A.T @ B.T`.

The transpose shows up constantly because of a convention. In data, each example is a **row**, so a batch of images is a matrix `X` of shape `(N, 64)`. To score every image at once, the 64 must sit on the inside:

```python
batch_scores = Xc[test] @ W.T + b                 # (497, 64) @ (64, 10) -> (497, 10)
accuracy = (batch_scores.argmax(axis=1) == y[test]).mean()
```

```text
   batch: X (497, 64) @ W.T (64, 10) -> (497, 10)
   this one-matrix classifier gets 89.9% of 497 unseen digits right
```

One matrix of averages, no training, about nine digits in ten correct. Lesson 35's network stored its weights already transposed, with shape `(inputs, outputs)`, so that it could write `X @ W`. PyTorch stores them as `(outputs, inputs)` and computes `x @ W.T`. Both are the same mathematics. When you read someone's code, find out which convention it uses before anything else.

## Rank: how many independent directions

The **rank** of a matrix is the number of independent directions in its output: the dimension of the space its outputs can reach. A matrix can have many entries and still do very little.

```text
   outer product of two vectors, (64, 64):  rank 1
   (64, 4) @ (4, 64) -> (64, 64):        rank 4   (4096 entries described by 512 numbers)
   random (64, 64) matrix:                 rank 64
   our layer W (10, 64):                       rank 10   (never more than the smaller side)
```

The **outer product** `np.outer(u, v)` builds a matrix in which every row is a multiple of `v`. Whatever you feed it, the output lies along a single line, so its rank is 1. A product that passes through a bottleneck 4 numbers wide has rank at most 4, because everything must squeeze through those 4 numbers. The rank can never exceed the smaller of the two sides, and the rank of a product can never exceed the rank of either factor.

A matrix is **low rank** when its rank is much smaller than its size, and such a matrix can be stored and applied as two thin factors. That is LoRA from Lesson 42 in one line: the update to a large weight matrix is forced to be `B @ A` with a small inner size, so a 64 by 64 change costs 512 numbers instead of 4,096. The saving grows with the size of the matrix.

## Eigenvectors, as intuition only

Most vectors change direction when a matrix is applied. For a square matrix there may be special directions that do not: the vector comes out pointing the same way, only longer or shorter. Such a vector is an **eigenvector**, and the factor by which it is scaled is its **eigenvalue**.

```text
   C @ [1. 1.] = [3. 3.]   same direction, 3 times as long
   C @ [ 1. -1.] = [ 1. -1.]   same direction, unchanged length
   C @ [1. 0.] = [2. 1.]   any other vector is turned
```

Here `C` is the matrix `[[2, 1], [1, 2]]`. Along its eigenvectors it acts as plain multiplication by a number, which makes them the natural axes for understanding it. That is as far as we need to go. Two cautions: eigenvectors exist only for square matrices, and not every square matrix has real ones (the quarter turn above moves every direction). The tool that works for any matrix of any shape comes next.

## The singular value decomposition

The **singular value decomposition** (SVD) says that every matrix, of any shape, can be written as three simple steps: `M = U @ diag(s) @ Vt`. The rows of `Vt` are a set of perpendicular input directions. The numbers in `s`, the **singular values**, say how strongly the matrix responds to each of those directions; they are never negative and come sorted from largest to smallest. The columns of `U` are the matching perpendicular output directions. So any matrix is: measure the input along some special directions, scale each measurement, and rebuild the output from special directions on the other side.

Equivalently, the matrix is a sum of rank-1 pieces (outer products), each weighted by one singular value, in order of importance. Keep only the first `k` pieces and you have a rank-`k` matrix. A classical result (the Eckart-Young theorem) says that this is the **best** rank-`k` copy of the original: no other rank-`k` matrix has a smaller squared error.

```python
def truncate(U, s, Vt, k):
    """Keep only the k largest singular values: the best rank-k copy of the matrix."""
    return (U[:, :k] * s[:k]) @ Vt[:k]

def relative_error(original, approx):
    return np.linalg.norm(original - approx) / np.linalg.norm(original)
```

First on a single image, treated as an 8 by 8 matrix:

```text
   singular values: [2.906 1.398 0.801 0.612 0.325 0.115 0.    0.   ]
   U @ diag(s) @ Vt rebuilds it exactly: True
     rank 1:  17 numbers instead of 64, relative error 0.518
     rank 2:  34 numbers instead of 64, relative error 0.314
     rank 4:  68 numbers instead of 64, relative error 0.101
     rank 8: 136 numbers instead of 64, relative error 0.000
```

The singular values fall quickly, and two are zero: this image's first and last columns are blank, so its rank is 6. The example's figure shows the 3 emerging as pieces are added. Notice the storage column, though. A rank-`k` copy of an `m` by `n` matrix costs `k * (m + n + 1)` numbers, and for an 8 by 8 matrix that is no saving at all by rank 4. Low rank pays only when the matrix is large.

So take the whole dataset as one 1797 by 64 matrix, and for comparison a matrix of pure random noise of the same shape. The last column is the accuracy of the template classifier when it is given the compressed images:

```text
     rank   numbers kept   share of original   digits   pure noise   accuracy
        1          1,862                1.6%    0.923        0.989      25.6%
        2          3,724                3.2%    0.846        0.978      51.7%
        4          7,448                6.5%    0.716        0.957      74.6%
        8         14,896               13.0%    0.571        0.914      86.3%
       16         29,792               25.9%    0.388        0.828      89.5%
       32         59,584               51.8%    0.183        0.649      90.1%
       64        119,168              103.6%    0.000        0.000      89.9%
   error at rank 8 predicted from the discarded singular values alone: 0.571
   eigenvalues of Xc.T @ Xc equal the squared singular values: True
```

Three things to read from this table.

*   **Real data has structure; noise does not.** At rank 16 the digits are rebuilt with a relative error of 0.388, the noise with 0.828. Structure is what makes compression possible, and noise has no shortcut.
*   **Reconstruction error is not usefulness.** At rank 16 the error is still 0.388, yet the classifier scores 89.5% against 89.9% on the originals. A quarter of the numbers kept almost everything the task needed. Always measure the thing you care about, not only the error of the copy.
*   **The singular values tell you the error in advance.** The relative error at rank `k` is the square root of the discarded squared singular values over all of them, so you can choose `k` by looking at `s` alone.

The last line of output ties the previous section in: the squared singular values of a matrix are the eigenvalues of `M.T @ M`. Applied to centred data, the SVD is principal component analysis, the dimension-reduction method Day 4 described. Lesson 42 printed the singular values of a fine-tuning update for the same reason: to see how few directions carried most of the change.

## Norms: the size of a vector or a matrix

A **norm** is a single non-negative number for how big something is. For vectors, three are common: **L2**, the ordinary length; **L1**, the sum of absolute values; and the **max norm**, the largest absolute entry. For matrices, the **Frobenius norm** treats the table as one long vector and takes its L2 length, and the **spectral norm** is the largest singular value: the most the matrix can stretch any input of length 1.

```text
   vector x:  L2 2.376   L1 14.097   max 0.738
   matrix W:  Frobenius 4.446 = sqrt(sum of squared singular values) 4.446
   largest singular value of W: 2.413   the most W stretched 200 unit images: 1.997   its favourite direction Vtw[0]: 2.413
```

Norms are how training code talks about size. Dividing a vector by its L2 norm gives a **unit vector** (length 1), which is how embeddings are prepared so that a dot product equals a cosine. Gradient clipping in Lesson 41 rescales the gradient when its norm exceeds a limit. Weight decay pulls the norm of the weights down. The `relative_error` above is a ratio of two Frobenius norms.

## Common mistakes, when not to, and how to know it is working

**Shape errors.** Write the shape beside every line, as the comments above do, and check that the inner sizes meet. When numpy complains, read the two sizes it names. Most "maths bugs" in model code are shape bugs.

**Rows against columns.** A 1-D numpy array is neither a row nor a column, and transposing it does nothing:

```text
   1-D arrays have no orientation: x.shape (64,), x.T.shape (64,), x[:, None].shape (64, 1)
```

Subtract a `(64, 1)` array from a `(64,)` array and broadcasting (Lesson 31) silently produces a 64 by 64 table instead of an error.

**`*` when you meant `@`.** With two matrices of the same shape, both run, and they mean different things:

```text
   P @ Q = [[2, 1], [4, 3]]   matrix product: rows of P dotted with columns of Q
   P * Q = [[0, 2], [3, 0]]   elementwise: a different operation with the same shapes
```

How do you know your linear algebra is right? Check shapes first. Then check one entry by hand, as we did for score 4. Then check an identity that must hold, such as `np.allclose(U @ np.diag(s) @ Vt, M)`. Compare decimal numbers with `np.allclose`, never `==`, because floating-point arithmetic rounds.

When not to reach for these tools: cosine similarity discards length, so do not use it where magnitude carries meaning. A low-rank copy is only good if the singular values fall quickly, so look at them first; on a matrix that behaves like noise it throws away real content. A full SVD is expensive, with a cost that grows roughly as `m * n * min(m, n)`, so on very large matrices people compute only the leading few singular values with approximate methods.

What changes at scale is size, not kind. A large language model's vectors have thousands of entries and its weight matrices have millions. Data arrives as arrays with three or more axes (batch, position, feature), and `@` then multiplies the last two axes for every item in the batch. The arithmetic runs on graphics processors in 16-bit or 32-bit floating point, where rounding is coarser than in numpy's default 64-bit. The rules on this page are unchanged.

## Where this leads

Our explorer can now read `W @ x` as a stack of dot products, a chain of layers as a product of matrices, and LoRA as a statement about rank. What linear algebra does not say is how the numbers in `W` should change to make the model better. That is a question about slopes. Lesson 52 turns to calculus: gradients, the chain rule, and backpropagation written in matrix form, where the transposes in Lesson 35's backward pass finally get their explanation.

---

*"Every map of the giant is a table of numbers; learn what a table does to an arrow, and the maps begin to read themselves."*

**End of Lesson 51**

---
