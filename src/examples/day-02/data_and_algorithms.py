"""
Day 2 Example: The Building Blocks - Data and Algorithms
This script walks through the preprocessing steps from the lesson on a tiny
dataset (cleaning, scaling, encoding) and then runs a very simple algorithm.
"""
import pandas as pd
import numpy as np

def main():
    # Create a small structured dataset with missing values
    data = {
        'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
        'Age': [25, np.nan, 30, 22, 28],
        'City': ['Paris', 'Tokyo', 'Paris', 'Lima', 'Tokyo'],
        'Score': [85, 90, np.nan, 88, 92]
    }
    df = pd.DataFrame(data)
    print("Original Data:")
    print(df)

    print("\nStep 1: Data Cleaning (fill missing values with the column mean)")
    df['Age'] = df['Age'].fillna(df['Age'].mean())
    df['Score'] = df['Score'].fillna(df['Score'].mean())
    print(df)

    print("\nStep 2: Normalization (rescale Age to the range 0 to 1)")
    age_min, age_max = df['Age'].min(), df['Age'].max()
    df['Age_scaled'] = (df['Age'] - age_min) / (age_max - age_min)
    print(df[['Name', 'Age', 'Age_scaled']])

    print("\nStep 3: Encoding Categorical Data (one 0/1 column per city)")
    city_columns = pd.get_dummies(df['City'], prefix='City').astype(int)
    print(pd.concat([df[['Name', 'City']], city_columns], axis=1))

    print("\nStep 4: Simple Algorithm (calculate the average score)")
    avg_score = df['Score'].mean()
    print(f"Average Score: {avg_score:.2f}")

if __name__ == "__main__":
    main()
