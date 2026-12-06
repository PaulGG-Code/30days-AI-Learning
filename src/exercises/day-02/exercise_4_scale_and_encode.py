"""
Day 2, Exercise 4: Scale numbers and encode categories

This is the cleaned table from Exercise 3. Algorithms need numbers on
comparable scales, and they cannot use text such as city names directly.
Follow the TODO comments to transform the table.
"""
import pandas as pd

df = pd.DataFrame({
    "Name":   ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farid"],
    "Age":    [34.0, 41.0, 36.0, 29.0, 36.0, 38.0],
    "City":   ["Lima", "Oslo", "Lima", "Cairo", "Oslo", "Cairo"],
    "Income": [52000.0, 61000.0, 48000.0, 58000.0, 75000.0, 58000.0],
})

print("Before:")
print(df)

# TODO 1: add a column "Age_scaled" using min-max normalization:
#         (value - column minimum) / (column maximum - column minimum)
#         The youngest person should get 0.0 and the oldest 1.0.

# TODO 2: add a column "Income_scaled" in exactly the same way.

# TODO 3: one-hot encode the City column with
#         pd.get_dummies(df["City"], prefix="City").astype(int)
#         and join the new columns onto df with pd.concat([df, new_columns], axis=1).

print("\nAfter:")
print(df.drop(columns=["Age", "Income"]).round(2))
