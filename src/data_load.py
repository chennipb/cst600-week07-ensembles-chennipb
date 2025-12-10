"""Load dataset and provide train/test split."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd

RANDOM_STATE = 42  # CENTRALIZED RANDOM STATE - document this in README

def load_data(test_size=0.2, random_state=RANDOM_STATE):
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns=['target'])
    y = data.frame['target']
    feature_names = X.columns.tolist()
    class_names = data.target_names.tolist()
    # stratified split to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, feature_names, class_names

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feats, classes = load_data()
    print("Train size:", X_train.shape, "Test size:", X_test.shape)
