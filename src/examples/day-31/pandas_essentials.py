"""
Lesson 31 Example (part 2 of 2): pandas essentials on the Wine dataset

pandas puts labels on top of numpy: a DataFrame is a table whose columns have
names and can have different types. It is the tool for looking at data,
cleaning it and summarising it before a model ever sees it.

  1. DataFrame from a dict         5. missing values: find, drop, fill
  2. DataFrame from sklearn data   6. adding columns (and the chained-assignment trap)
  3. selecting rows and columns    7. back to numpy for scikit-learn
  4. boolean filters, groupby      8. a simple plot

Runs in the browser: numpy, pandas, scikit-learn and matplotlib only.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine

pd.set_option("display.width", 120)          # keep wide tables on one line
pd.set_option("display.precision", 2)

# --- 1. A DataFrame from a dict: each key becomes a column --------------------
supplies = pd.DataFrame({
    "item": ["rope", "lantern", "map", "rations"],
    "weight_kg": [3.5, 1.2, 0.1, 6.0],
    "packed": [True, True, False, True],
})
print("1. A DataFrame from a dict")
print(supplies)
print("Total weight of packed items:", supplies.loc[supplies["packed"], "weight_kg"].sum(), "kg")

# --- 2. A DataFrame from scikit-learn data ------------------------------------
# as_frame=True returns the data as a DataFrame: 13 measurements plus "target".
wine = load_wine(as_frame=True)
df = wine.frame
# Add a readable name for the grape variety (target is 0, 1 or 2).
df["variety"] = df["target"].map({0: "variety_A", 1: "variety_B", 2: "variety_C"})
print("\n2. The Wine data as a DataFrame")
print("Shape:", df.shape)
print(df[["alcohol", "malic_acid", "magnesium", "proline", "variety"]].head())

# --- 3. Selecting columns and rows --------------------------------------------
print("\n3. Selecting")
alcohol = df["alcohol"]                       # one column -> a Series (1-D)
two_columns = df[["alcohol", "hue"]]          # a list of columns -> a DataFrame (2-D)
print("One column is a Series of shape", alcohol.shape,
      "; two columns are a DataFrame of shape", two_columns.shape)
# .loc selects by LABEL (row label, column name); .iloc selects by POSITION.
print("df.loc[0, 'alcohol']:", df.loc[0, "alcohol"], "  df.iloc[0, 0]:", df.iloc[0, 0])
print("Rows 0-2, two columns, by position:")
print(df.iloc[0:3, 0:2])

# --- 4. Boolean filters and groupby -------------------------------------------
print("\n4. Filtering and grouping")
strong = df[df["alcohol"] > 14]               # keep rows where the condition is true
print("Wines with alcohol above 14:", len(strong))
# Combine conditions with & (and) or | (or). Each condition needs its own brackets.
strong_and_pale = df[(df["alcohol"] > 14) & (df["color_intensity"] < 5)]
print("...that are also pale (color_intensity below 5):", len(strong_and_pale))

# groupby: split the rows into groups, compute something per group, combine.
print("\nWines per variety:")
print(df["variety"].value_counts().sort_index().to_string())
print("\nMean of three measurements per variety:")
print(df.groupby("variety")[["alcohol", "color_intensity", "proline"]].mean())
print("\nSeveral statistics of one column per variety:")
print(df.groupby("variety")["alcohol"].agg(["count", "min", "mean", "max"]))

# --- 5. Missing values --------------------------------------------------------
# This dataset is complete, which real data almost never is. So we knock out
# 15 magnesium readings on purpose (NaN, "not a number", marks a missing value).
rng = np.random.default_rng(42)
missing_rows = rng.choice(len(df), size=15, replace=False)
df.loc[missing_rows, "magnesium"] = np.nan

print("\n5. Missing values")
print("Find: missing values per column (only columns that have any):")
missing_per_column = df.isna().sum()
print(missing_per_column[missing_per_column > 0].to_string())
print("Mean magnesium, skipping the gaps (pandas does this by default):",
      round(df["magnesium"].mean(), 2))

dropped = df.dropna()                         # drop every row that has a gap
print(f"Drop: dropna() keeps {len(dropped)} of {len(df)} rows")

median = df["magnesium"].median()             # fill the gaps with a typical value
df["magnesium"] = df["magnesium"].fillna(median)
print(f"Fill: fillna(median={median}) leaves {int(df['magnesium'].isna().sum())} missing values")

# --- 6. Adding a column, and the chained-assignment trap ----------------------
print("\n6. New columns")
# Arithmetic on columns is vectorised, exactly like numpy.
df["phenol_ratio"] = df["flavanoids"] / df["total_phenols"]
print("New column phenol_ratio, mean per variety:")
print(df.groupby("variety")["phenol_ratio"].mean().round(2).to_string())

# WRONG: two sets of brackets in a row. The filter makes a temporary copy, the
# new column lands on that copy, and the copy is thrown away. pandas warns.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")           # hide the warning to keep the output tidy
    df[df["alcohol"] > 14]["strong"] = True
print("After the chained assignment, does df have a 'strong' column?", "strong" in df.columns)

# RIGHT: one .loc call that names the rows AND the column.
df["strong"] = False
df.loc[df["alcohol"] > 14, "strong"] = True
print("After .loc, wines marked strong:", int(df["strong"].sum()))

# --- 7. Back to numpy ---------------------------------------------------------
# scikit-learn wants plain number grids. Pick the numeric columns and convert.
feature_names = ["alcohol", "color_intensity", "proline"]
X = df[feature_names].to_numpy()
y = df["target"].to_numpy()
print("\n7. Back to numpy: X is", type(X).__name__, X.shape, X.dtype, " y is", type(y).__name__, y.shape)

# --- 8. A simple plot ---------------------------------------------------------
# One histogram of alcohol per variety, drawn on the same axes.
df.groupby("variety")["alcohol"].plot.hist(bins=12, alpha=0.6, legend=True)
plt.xlabel("alcohol (% by volume)")
plt.ylabel("number of wines")
plt.title("Alcohol content by grape variety")
plt.tight_layout()
plt.show()
