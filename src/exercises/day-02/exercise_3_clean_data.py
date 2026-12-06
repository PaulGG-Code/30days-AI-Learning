"""
Day 2, Exercise 3: Clean a messy table

The table below has three problems: a duplicated row, an impossible age,
and missing values. Run the file to see them, then fix them by following
the TODO comments.
"""
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "Name":   ["Ana", "Ben", "Chloe", "Ben", "Dev", "Elif", "Farid"],
    "Age":    [34, 41, np.nan, 41, 29, 250, 38],
    "City":   ["Lima", "Oslo", "Lima", "Oslo", "Cairo", "Oslo", "Cairo"],
    "Income": [52000, 61000, 48000, 61000, np.nan, 75000, 58000],
})

print("Raw data:")
print(df)

# TODO 1: remove the duplicated row with df.drop_duplicates()
#         (then call .reset_index(drop=True) so the rows are numbered 0, 1, 2, ...)

# TODO 2: nobody is 250 years old. Replace any Age above 120 with np.nan
#         so that it is treated as missing. Hint: df.loc[df["Age"] > 120, "Age"] = np.nan

# TODO 3: fill the missing Age and Income values with the MEDIAN of their column.
#         Hint: df["Age"] = df["Age"].fillna(df["Age"].median())

print("\nCleaned data:")
print(df)
print(f"\nRows: {len(df)}, missing values left: {int(df.isna().sum().sum())}")
