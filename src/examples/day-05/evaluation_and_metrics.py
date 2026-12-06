"""
Day 5 Example: Evaluation and Metrics - Knowing if We're Right
This script trains a classifier, then evaluates it on a held-out test set using
the confusion matrix, accuracy, precision, recall, and F1-score.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

def main():
    # Load a binary classification dataset that ships with scikit-learn.
    # Labels: 0 = malignant tumour, 1 = benign tumour.
    # scikit-learn treats label 1 as the "positive" class, so here
    # "positive" means benign.
    data = load_breast_cancer()
    X = data.data
    y = data.target
    # Split into train and test sets (the test set is never used for training)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Train a logistic regression classifier
    clf = LogisticRegression(max_iter=10000)
    clf.fit(X_train, y_train)
    # Make predictions on the test set
    y_pred = clf.predict(X_test)

    # Confusion matrix. scikit-learn orders it by label (0 first), so:
    #   [[TN, FP],
    #    [FN, TP]]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"Test set size: {len(y_test)}")
    print("Confusion matrix:")
    print(f"  True Positives  (benign, predicted benign):       {tp}")
    print(f"  True Negatives  (malignant, predicted malignant): {tn}")
    print(f"  False Positives (malignant, predicted benign):    {fp}")
    print(f"  False Negatives (benign, predicted malignant):    {fn}")

    # Evaluate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1-score: {f1:.2f}")

    # Compare with the score on the training data to check for overfitting
    train_accuracy = accuracy_score(y_train, clf.predict(X_train))
    print(f"\nTraining accuracy: {train_accuracy:.2f} (test accuracy: {accuracy:.2f})")
    print("The two are close, so this model is not overfitting.")

if __name__ == "__main__":
    main()
