These exercises practise recognising types of data and choosing preprocessing steps, then cleaning and transforming a small table yourself.

## Exercise 1: What type of data is it?

Say whether each of these is structured, semi-structured or unstructured data, and give a one-line reason.

1. A spreadsheet of a shop's sales, with columns for date, product ID, quantity and price.
2. A folder of 5,000 customer voicemail recordings.
3. A weather service's reply to a program, sent as JSON: `{"city": "Oslo", "temp_c": 4, "wind": {"speed": 12, "dir": "NW"}}`
4. The text of 10,000 product reviews.
5. An email, including its "From", "To", "Date" and "Subject" fields and its body.

<details>
<summary>Show answer</summary>

1. **Structured.** Every row has the same fixed columns, each with a known meaning and type.
2. **Unstructured.** Audio has no predefined fields; the meaning has to be extracted.
3. **Semi-structured.** The labels ("city", "temp_c") organise the data, and values can be nested, but there is no rigid table.
4. **Unstructured.** Free text, with no fixed format.
5. **Semi-structured** is the best answer. The header fields are labelled and predictable, while the body is unstructured text. If you answered "both", you saw the same thing.

</details>

## Exercise 2: Choose the preprocessing step

A gym wants to predict which members will cancel. Its data has the problems below. For each one, name the preprocessing step from the lesson that deals with it and say in one sentence what you would do.

1. The "age" column is empty for 8% of members.
2. "Membership type" is stored as the words "basic", "plus" and "premium".
3. "Visits per month" ranges from 0 to 30, while "yearly fee" ranges from 200 to 2,000.
4. The data has each member's join date and today's date, but you suspect that how long someone has been a member is what matters.
5. One member is recorded as visiting 900 times in a month.

<details>
<summary>Show answer</summary>

1. **Data cleaning (missing values).** Fill the gaps with a typical value such as the median age (imputation), or drop those rows if you can afford to lose them.
2. **Encoding categorical data.** Turn the words into numbers, for example one 0/1 column per membership type.
3. **Normalization/standardization.** Rescale both columns to a similar range so that the fee does not dominate just because its numbers are larger.
4. **Feature engineering.** Create a new feature, "months as a member", from the two dates.
5. **Data cleaning (errors/noise).** 900 visits in a month is impossible, so treat it as an error: correct it if the true value can be found, otherwise mark it as missing and handle it as in point 1.

</details>

## Exercise 3: Clean a messy table

Open the "Run it" tab and pick `exercise_3_clean_data.py` from the file list. It builds a table of seven people that has a duplicated row, an impossible age and two missing values. Follow the three `# TODO` comments to:

1. remove the duplicated row,
2. turn the impossible age into a missing value,
3. fill every missing Age and Income with the median of its column.

You are done when the last line prints `Rows: 6, missing values left: 0`.

<details>
<summary>Show answer</summary>

```python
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

# 1. Remove the duplicated row (Ben appears twice)
df = df.drop_duplicates().reset_index(drop=True)

# 2. An age of 250 is an error, so treat it as missing
df.loc[df["Age"] > 120, "Age"] = np.nan

# 3. Fill the gaps with the median of each column
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Income"] = df["Income"].fillna(df["Income"].median())

print("\nCleaned data:")
print(df)
print(f"\nRows: {len(df)}, missing values left: {int(df.isna().sum().sum())}")
```

Expected output:

```
Raw data:
    Name    Age   City   Income
0    Ana   34.0   Lima  52000.0
1    Ben   41.0   Oslo  61000.0
2  Chloe    NaN   Lima  48000.0
3    Ben   41.0   Oslo  61000.0
4    Dev   29.0  Cairo      NaN
5   Elif  250.0   Oslo  75000.0
6  Farid   38.0  Cairo  58000.0

Cleaned data:
    Name   Age   City   Income
0    Ana  34.0   Lima  52000.0
1    Ben  41.0   Oslo  61000.0
2  Chloe  36.0   Lima  48000.0
3    Dev  29.0  Cairo  58000.0
4   Elif  36.0   Oslo  75000.0
5  Farid  38.0  Cairo  58000.0

Rows: 6, missing values left: 0
```

The order of the steps matters. If you filled the missing ages before removing the 250, the impossible value would still be in the table. If you had used the mean instead of the median without removing it, that single bad value would have pulled the fill value up to about 78. The median is the middle value, so it is much less affected by extreme values, which is why it is a common choice for filling gaps.

</details>

## Exercise 4: Scale numbers and encode categories

Open the "Run it" tab and pick `exercise_4_scale_and_encode.py`. It starts with the cleaned table from Exercise 3. Follow the `# TODO` comments to:

1. add an `Age_scaled` column using min-max normalization, so the youngest person gets 0.0 and the oldest 1.0,
2. add an `Income_scaled` column in the same way,
3. one-hot encode `City` into one 0/1 column per city.

You are done when the "After" table has five new columns and every number in them is between 0 and 1.

<details>
<summary>Show answer</summary>

```python
import pandas as pd

df = pd.DataFrame({
    "Name":   ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farid"],
    "Age":    [34.0, 41.0, 36.0, 29.0, 36.0, 38.0],
    "City":   ["Lima", "Oslo", "Lima", "Cairo", "Oslo", "Cairo"],
    "Income": [52000.0, 61000.0, 48000.0, 58000.0, 75000.0, 58000.0],
})

print("Before:")
print(df)

# 1. Min-max normalization: youngest becomes 0.0, oldest becomes 1.0
df["Age_scaled"] = (df["Age"] - df["Age"].min()) / (df["Age"].max() - df["Age"].min())

# 2. The same for Income
df["Income_scaled"] = (df["Income"] - df["Income"].min()) / (df["Income"].max() - df["Income"].min())

# 3. One-hot encoding: one 0/1 column per city
new_columns = pd.get_dummies(df["City"], prefix="City").astype(int)
df = pd.concat([df, new_columns], axis=1)

print("\nAfter:")
print(df.drop(columns=["Age", "Income"]).round(2))
```

Expected output:

```
Before:
    Name   Age   City   Income
0    Ana  34.0   Lima  52000.0
1    Ben  41.0   Oslo  61000.0
2  Chloe  36.0   Lima  48000.0
3    Dev  29.0  Cairo  58000.0
4   Elif  36.0   Oslo  75000.0
5  Farid  38.0  Cairo  58000.0

After:
    Name   City  Age_scaled  Income_scaled  City_Cairo  City_Lima  City_Oslo
0    Ana   Lima        0.42           0.15           0          1          0
1    Ben   Oslo        1.00           0.48           0          0          1
2  Chloe   Lima        0.58           0.00           0          1          0
3    Dev  Cairo        0.00           0.37           1          0          0
4   Elif   Oslo        0.58           1.00           0          0          1
5  Farid  Cairo        0.75           0.37           1          0          0
```

Before scaling, incomes were in the tens of thousands and ages in the tens, so any algorithm that measures distances between people would have paid attention almost only to income. After scaling, both columns run from 0 to 1 and count equally. The city names have become numbers without inventing an order between them: a single column with Cairo = 1, Lima = 2, Oslo = 3 would wrongly tell the algorithm that Oslo is "more" than Lima.

</details>
