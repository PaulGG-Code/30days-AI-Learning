"""
Lesson 31, Exercise 4: Clean a table and summarise it

This extends the lesson's pandas example. The Wine table below has had 20
proline readings removed. Because we removed them ourselves, we still know the
true values, so we can measure how good each way of filling the gaps is.

The script runs as it is, but every answer is a placeholder. Fill in the TODOs.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

pd.set_option("display.width", 120)
pd.set_option("display.precision", 2)

# --- The data: the lesson's Wine table, with some proline values knocked out ---
df = load_wine(as_frame=True).frame
df["variety"] = df["target"].map({0: "variety_A", 1: "variety_B", 2: "variety_C"})
true_proline = df["proline"].copy()            # the answers, kept to one side
rng = np.random.default_rng(7)
gaps = rng.choice(len(df), size=20, replace=False)
df.loc[gaps, "proline"] = np.nan

# TODO 1: count the missing values in the proline column (isna, then sum).
n_missing = 0
print("Missing proline values:", n_missing)

# TODO 2: fill the gaps with the median of the WHOLE column.
#         Hint: df["proline"].fillna(df["proline"].median())
filled_global = df["proline"]                  # placeholder: nothing filled

# TODO 3: fill each gap with the median of that wine's OWN variety.
#         Hint: df.groupby("variety")["proline"].transform("median") gives, for
#         every row, the median proline of that row's variety. Pass it to fillna.
filled_by_variety = df["proline"]              # placeholder: nothing filled


def average_error(filled):
    """Average distance between the filled-in values and the true ones."""
    if filled.isna().any():
        return float("nan")                    # still has gaps: no score yet
    return (filled[gaps] - true_proline[gaps]).abs().mean()


print(f"Average error, whole-column median: {average_error(filled_global):.1f}")
print(f"Average error, per-variety median:  {average_error(filled_by_variety):.1f}")

# TODO 4: store the better filled column back into df["proline"], then build a
#         summary with one row per variety and these columns:
#           wines          how many wines (count of any column)
#           mean_alcohol   mean of "alcohol"
#           mean_proline   mean of "proline"
#           share_strong   share of wines with alcohol above 13
#         Hint: first add a True/False column df["strong"] = df["alcohol"] > 13.
#         The mean of a True/False column is the share of Trues. Then
#         df.groupby("variety").agg(wines=("alcohol", "count"), ...) builds
#         each summary column from a (column, statistic) pair.
summary = "(no summary yet)"
print("\nSummary per variety:")
print(summary)
