
# Lesson 31: Your toolkit: numpy and pandas in one sitting

## Why the explorer stops to sharpen the tools

Every code example since Day 3 has begun with the same two lines, `import numpy as np` and, a little later, `import pandas as pd`. Our explorer has been carrying these two tools the whole way without ever unpacking them properly. This lesson unpacks them.

The reason to do it now is practical. When a model misbehaves, the cause is usually not the model. It is a table with a gap in it, an array of the wrong shape, or a column that was quietly turned into whole numbers. You can only find those problems if you can read and reshape data yourself.

Two libraries cover almost all of it:

*   **numpy** provides the **array**: a grid of numbers that all have the same type, plus fast maths on whole grids at once.
*   **pandas** provides the **DataFrame**: a table with named columns, built on top of numpy arrays, for looking at data, cleaning it and summarising it.

We carry one dataset through the whole lesson: the Wine data from Day 25's exercises (178 wines, 13 chemical measurements each, 3 grape varieties). There are two runnable files, `numpy_essentials.py` and `pandas_essentials.py`. Every snippet below is taken from them.

## numpy: a grid of numbers

A Python list is a general container. It can hold anything, so Python cannot assume anything about what is inside. An array holds numbers of one type in one block of memory, and that restriction is what makes it fast and what makes maths on it mean what you expect:

```python
as_list = [1.0, 2.0, 3.0]
as_array = np.array([1.0, 2.0, 3.0])
print("   list  * 2 ->", as_list * 2, "  (the list is repeated)")
print("   array * 2 ->", as_array * 2, "               (every number is doubled)")
```

```text
   list  * 2 -> [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]   (the list is repeated)
   array * 2 -> [2. 4. 6.]                (every number is doubled)
```

### Shape and indexing

Every array has a **shape**: a tuple giving its length along each **axis** (direction). The Wine features are a 2-D array of shape `(178, 13)`: 178 rows (wines) and 13 columns (measurements). When something goes wrong in numerical code, printing `.shape` is the first thing to do.

You pick out parts of an array with square brackets, one entry per axis, separated by a comma. A colon means "everything along this axis", and `a:b` is a **slice**: positions `a` up to but not including `b`.

```python
print("   X[0, 0]    (first wine, first column: alcohol):", X[0, 0])
print("   X[0, :3]   (first wine, first three columns): ", X[0, :3])
print("   X[:4, 0]   (alcohol of the first four wines):  ", X[:4, 0])
print("   X[-1, 0]   (alcohol of the last wine):         ", X[-1, 0])
```

```text
   X[0, 0]    (first wine, first column: alcohol): 14.23
   X[0, :3]   (first wine, first three columns):  [14.23  1.71  2.43]
   X[:4, 0]   (alcohol of the first four wines):   [14.23 13.2  13.16 14.37]
   X[-1, 0]   (alcohol of the last wine):          14.13
```

You can also index with a **boolean mask**: an array of True/False values, one per row. `X[:, 0] > 14.0` compares every wine's alcohol with 14 and returns 178 answers. Using that as an index keeps only the rows marked True:

```python
strong = X[:, 0] > 14.0              # one True/False per wine
print("   wines with alcohol above 14:", strong.sum(), "-> X[strong].shape:", X[strong].shape)
```

```text
   wines with alcohol above 14: 22 -> X[strong].shape: (22, 13)
```

### axis: which direction collapses

Functions such as `sum`, `mean`, `max` and `std` take an `axis` argument. The axis you name is the one that disappears. On our `(178, 13)` array, `X.mean(axis=0)` collapses the 178 rows and leaves 13 numbers, one mean per column. `X.mean(axis=1)` collapses the 13 columns and leaves 178 numbers, one per wine. With no axis you get a single number for the whole grid.

```text
   X.mean()             one number for everything: 69.13
   X.mean(axis=0).shape one mean per column:       (13,)
   X.mean(axis=1).shape one mean per wine:         (178,)
```

If you are unsure which axis you want, do not reason about it. Print the shape of the result and check that it is the size you expected.

### Broadcasting

Day 4 said to standardise features before clustering: subtract each column's mean and divide by its standard deviation. In numpy that is one line:

```python
col_mean = X.mean(axis=0)
col_std = X.std(axis=0)
X_std = (X - col_mean) / col_std
```

`X` has shape `(178, 13)` and `col_mean` has shape `(13,)`. They are not the same shape, yet the subtraction works. The rule that allows it is called **broadcasting**: numpy lines the two shapes up from the right, and two lengths are compatible if they are equal or one of them is 1. A length of 1 (or a missing axis) is stretched to match. Here 13 matches 13, and the missing row axis is stretched over all 178 rows, so every row has the same 13 means subtracted.

The same rule explains the error you will meet most often:

```python
row_mean = X.mean(axis=1)            # shape (178,)
try:
    X - row_mean                     # (178, 13) - (178,): 13 and 178 do not match
except ValueError as error:
    print("   (178, 13) - (178,) fails:", error)
# Fix: keep the collapsed axis as a length-1 axis, so the shape is (178, 1).
row_mean_2d = X.mean(axis=1, keepdims=True)
print("   (178, 13) - (178, 1) works:", (X - row_mean_2d).shape)
```

```text
   (178, 13) - (178,) fails: operands could not be broadcast together with shapes (178,13) (178,) 
   (178, 13) - (178, 1) works: (178, 13)
```

Lined up from the right, 13 meets 178 and neither is 1. With `keepdims=True` the shape is `(178, 1)`: now 13 meets 1, 178 meets 178, and each row has its own mean subtracted.

### Vectorised maths instead of loops

Writing `numbers * numbers` instead of a `for` loop is called **vectorising**. The loop still happens, but inside numpy's compiled code rather than in Python, one step at a time. The example sums the squares of a million numbers both ways:

```python
start = time.perf_counter()
total_loop = 0.0
for value in numbers:
    total_loop += value * value
loop_seconds = time.perf_counter() - start

start = time.perf_counter()
total_vec = np.sum(numbers * numbers)
vec_seconds = time.perf_counter() - start
```

On the machine used to write this lesson the loop took about 117 milliseconds and the numpy version about 4, with the same answer: roughly 30 times faster. The exact times change from run to run and from machine to machine, but the gap is always large. A good habit: if you find yourself writing a loop over the elements of an array, look for the numpy function that does the whole thing at once.

### Random numbers you can reproduce

Machine learning uses randomness everywhere: shuffling, splitting, starting weights. To make a run repeatable, create a **Generator** with a **seed** and draw all your random numbers from it. The same seed gives the same numbers every time.

```python
rng = np.random.default_rng(42)
print("   three dice rolls:    ", rng.integers(1, 7, size=3))
print("   three normal draws:  ", rng.normal(loc=0.0, scale=1.0, size=3))
shuffled = rng.permutation(len(X))   # the row numbers 0..177 in random order
```

Note that `rng.integers(1, 7)` excludes the upper end, like a slice. This is the same idea as the `random_state=42` you have been passing to scikit-learn.

### The dot product and matrix multiply

The **dot product** of two vectors of the same length multiplies them pair by pair and adds up the results. Day 6 described a neuron as a weighted sum of its inputs: that weighted sum is a dot product of the inputs and the weights.

```python
weights = rng.normal(size=13)        # one made-up weight per measurement
one_wine = X_std[0]
by_hand = sum(one_wine[i] * weights[i] for i in range(13))
```

```text
   by hand: -3.9346   np.dot: -3.9346
```

The `@` operator does this for many rows at once. That is **matrix multiplication**:

```python
all_scores = X_std @ weights
W = rng.normal(size=(13, 3))
print("   X_std @ W       ->", (X_std @ W).shape, "(inner sizes 13 and 13 must match)")
```

```text
   X_std @ weights -> (178,)  first three: [-3.93 -5.38  1.1 ]
   X_std @ W       -> (178, 3) (inner sizes 13 and 13 must match)
```

The shape rule is: `(n, k) @ (k, m)` gives `(n, m)`. The two inner sizes must be equal, and they disappear. `(178, 13) @ (13, 3)` gives three scores for each of 178 wines, which is exactly what one layer of a neural network computes before its activation function. Do not confuse `@` with `*`: on arrays, `*` multiplies element by element and follows the broadcasting rule instead.

## pandas: a table with names

A numpy array knows that column 0 exists. It does not know that column 0 is called alcohol. A **DataFrame** adds the labels: every column has a name, every row has a label (by default 0, 1, 2, ...), and different columns can hold different types. One column on its own is called a **Series**.

You can build a DataFrame from a dict, where each key becomes a column, or ask scikit-learn for one:

```python
wine = load_wine(as_frame=True)
df = wine.frame
# Add a readable name for the grape variety (target is 0, 1 or 2).
df["variety"] = df["target"].map({0: "variety_A", 1: "variety_B", 2: "variety_C"})
```

```text
Shape: (178, 15)
   alcohol  malic_acid  magnesium  proline    variety
0    14.23        1.71      127.0   1065.0  variety_A
1    13.20        1.78      100.0   1050.0  variety_A
2    13.16        2.36      101.0   1185.0  variety_A
```

The first things to run on any new table are `df.shape`, `df.head()` and `df.describe()` (count, mean, min, max and quartiles for each numeric column).

### Selecting and filtering

`df["alcohol"]` gives one column as a Series. `df[["alcohol", "hue"]]`, with a list inside the brackets, gives a smaller DataFrame. For rows and columns together there are two tools: `.loc` selects by label and `.iloc` selects by position, numpy-style.

```python
print("df.loc[0, 'alcohol']:", df.loc[0, "alcohol"], "  df.iloc[0, 0]:", df.iloc[0, 0])
```

Filtering rows uses the boolean mask idea from numpy:

```python
strong = df[df["alcohol"] > 14]               # keep rows where the condition is true
strong_and_pale = df[(df["alcohol"] > 14) & (df["color_intensity"] < 5)]
```

```text
Wines with alcohol above 14: 22
...that are also pale (color_intensity below 5): 2
```

Combine conditions with `&` (and) and `|` (or), not the words `and` and `or`, and put each condition in its own round brackets. Leaving the brackets out is a common source of confusing errors.

### groupby: split, compute, combine

The question "what is the average alcohol for each variety?" has a standard shape: split the rows into groups, compute something for each group, and combine the answers into a new table. That is `groupby`:

```python
print(df.groupby("variety")[["alcohol", "color_intensity", "proline"]].mean())
```

```text
           alcohol  color_intensity  proline
variety                                     
variety_A    13.74             5.53  1115.71
variety_B    12.28             3.09   519.51
variety_C    13.15             7.40   629.90
```

One line of code, and we have learned something real about the data: variety A has far more proline than the others, and variety B is the palest. A model will find those patterns too, but now we know what it will be leaning on. `.agg(["count", "min", "mean", "max"])` in place of `.mean()` computes several statistics at once.

### Missing values: find, drop or fill

Day 2 listed missing values as the first job of data cleaning. pandas marks a missing value as `NaN` ("not a number"). The Wine data has none, so the example removes 15 magnesium readings on purpose and then deals with them. There are three steps.

**Find.** `df.isna().sum()` counts the gaps in each column. Always run it.

**Drop.** `df.dropna()` removes every row that has a gap. It is simple and honest, but it throws away the other twelve good measurements in those rows.

**Fill.** `fillna` puts a stand-in value in each gap. The median of the column is a common choice because a few extreme values do not pull it around.

```python
dropped = df.dropna()                         # drop every row that has a gap
median = df["magnesium"].median()             # fill the gaps with a typical value
df["magnesium"] = df["magnesium"].fillna(median)
```

```text
magnesium    15
Mean magnesium, skipping the gaps (pandas does this by default): 99.8
Drop: dropna() keeps 163 of 178 rows
Fill: fillna(median=98.0) leaves 0 missing values
```

Neither choice is free. Dropping shrinks the data, and if the gaps are not random (say, one laboratory never measured magnesium) it also changes which wines are left. Filling invents values that were never measured. For a column that is mostly empty, the honest move is often to drop the column. One more warning, which Lesson 33 takes further: if you are going to train and test a model, the fill value should be computed from the training rows only.

### From table to model, and a picture

scikit-learn wants plain grids of numbers, so the last step before modelling is to pick the columns and convert with `df[feature_names].to_numpy()`. And because a DataFrame knows its column names, a useful plot is one line:

```python
df.groupby("variety")["alcohol"].plot.hist(bins=12, alpha=0.6, legend=True)
```

This draws one histogram of alcohol per variety on the same axes. Variety B sits clearly to the left of variety A, with C in between, which matches the group means above.

## Four mistakes that catch everyone

**1. Shape mismatches.** We saw one above. Two more to know: a 1-D array of shape `(178,)` is not the same as a column of shape `(178, 1)`, and scikit-learn wants features as 2-D even when there is one feature. Day 3's `.reshape(-1, 1)` did that conversion (`-1` means "work this length out for me").

**2. Views and copies.** A numpy slice does not copy the data. It is a **view**: a second window onto the same memory.

```python
original = np.array([10, 20, 30, 40])
view = original[:2]
view[0] = 999                        # this also changes `original`
```

```text
   after changing a slice, the original is: [999  20  30  40]
```

If you want an independent array, say so with `.copy()`. (Indexing with a boolean mask, by contrast, always makes a copy.)

**3. Chained assignment in pandas.** This line looks reasonable and does nothing:

```python
    df[df["alcohol"] > 14]["strong"] = True
```

The first pair of brackets builds a temporary filtered table. The second pair adds a column to that temporary table, which is then thrown away. `df` is unchanged, and pandas prints a warning. Depending on the pandas version, some chained assignments happen to work and others do not, so never rely on one. Name the rows and the column in a single `.loc` call:

```python
df["strong"] = False
df.loc[df["alcohol"] > 14, "strong"] = True
```

**4. dtype surprises.** An array has one **dtype** (data type) for all its elements. Build an array from whole numbers and you get an integer array, which silently drops decimals when you assign into it:

```text
   int array after counts[0] = 2.9: [2 2 3]  (2.9 became 2)
   [7, 8, 9] / 2  -> [3.5 4.  4.5]    true division gives floats
   [7, 8, 9] // 2 -> [3 4 4]          floor division stays integer
```

Nothing warned us that 2.9 became 2. If an array is going to hold measurements, create it with decimals (`np.array([1.0, 2.0, 3.0])`) or with `dtype=float`. In pandas, check `df.dtypes` after loading a file: a numeric column that shows as text usually has a stray non-numeric entry in it.

## When not to reach for them, and how to know it is working

numpy is for regular grids of numbers. For a handful of values, for text, or for records with different fields, plain Python lists and dicts are simpler and fast enough. pandas is for tables that fit in your computer's memory. And a loop over DataFrame rows is nearly always the wrong tool: it is slow, and a column operation, a filter or a `groupby` will do the job in one line.

You know you are using the toolkit well when three things are true. You print shapes before and after each step and they are what you predicted. Your results do not change when you run the script again, because every random choice comes from a seeded generator. And you have looked at the table (`head`, `describe`, `isna().sum()`, one plot) before fitting any model to it.

## Where this leads

Every later lesson stands on these two libraries. The trees of Lesson 32 take the arrays we built here. Lesson 33 builds a careful pipeline around a DataFrame with gaps and text columns in it. And Lesson 34 stores everything an agent has learned in a single numpy array and reads its decisions out with one call to `argmax`. Our explorer packs the tools away again, this time knowing what each one is for.

---

*"A sharp tool does not make the journey shorter, but it stops the small jobs from becoming the journey."*

**End of Lesson 31**

---
